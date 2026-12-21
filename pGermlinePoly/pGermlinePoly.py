"""Inference and simulation of germline polymorphism in clonal sequencing data."""

import logging
import msprime
import numpy as np
import warnings

from poly_utils import (
    loglik_ratio,
    var_loglik,
    geno_loglik_2d,
    log_posterior_germline,
    observed_loglik_site,
    e_step_all,
    e_step_stats,
    build_pair_index,
    max_threads,
    kappa_score,
    kappa_score_pairs,
    het_conc_score,
    sum_log_betabinom,
)
from scipy.optimize import minimize, minimize_scalar, brentq
from scipy.special import expit, gammaln, log_expit
from scipy.stats import beta, binom, chi2, norm, poisson, uniform

logger = logging.getLogger(__name__)


class ReadCountUtils:
    """Shared utilities for classes backed by an (M, J, 2) biallelic read-count array.

    Not intended for direct use; inherit from this class to gain validated
    array construction, per-site pooled VAF, and minor-allele re-orientation.
    """

    @staticmethod
    def validate_X(X):
        """Validate shape and return a contiguous integer read-count array.

        Parameters
        ----------
        X : numpy.ndarray
            Read-count array of shape (M, J, 2), where the last dimension
            holds [ref_reads, alt_reads] per clone.

        Returns
        -------
        numpy.ndarray
            Contiguous array of the same shape. int32 and int64 input keep
            their dtype (no copy if already contiguous, so callers that share
            X keep sharing it); any other dtype is converted to int64. The
            CLI passes int32, which halves the largest array in memory.

        Raises
        ------
        ValueError
            If X is not 3-D or its last dimension is not 2.
        """
        if X.ndim != 3 or X.shape[2] != 2:
            raise ValueError(
                "X must be a 3-D array with shape[-1] == 2 "
                f"(ref, alt per clone), got shape {X.shape}"
            )
        if X.dtype in (np.int32, np.int64):
            return np.ascontiguousarray(X)
        return np.ascontiguousarray(X, dtype=np.int64)

    @property
    def pooled_vaf(self):
        r"""Per-site pooled alt allele frequency, shape (M,).

        .. math::

           \hat{p}_k = \frac{\sum_{j=1}^{J} a_{kj}}
                            {\max\!\left(\sum_{j=1}^{J} n_{kj},\, 1\right)}

        where :math:`a_{kj}` and :math:`n_{kj}` are the alt and total read
        counts for clone j at site k.  Sites with zero total depth receive a
        frequency of 0.
        """
        alt = self.X[:, :, 1].sum(axis=1).astype(np.float64)
        tot = self.X.sum(axis=(1, 2)).clip(min=1).astype(np.float64)
        return alt / tot

    def reorient_to_minor_allele(self):
        """Re-orient all sites so that the alt column tracks the minority allele.

        For each site where the pooled alt allele frequency exceeds 0.5 the
        ref and alt read columns in ``self.X`` are swapped in-place.  Stores
        ``self.flipped`` (bool array, shape (M,)) so callers can convert
        reported statistics back to the original ALT-allele orientation.
        """
        self.flipped = self.pooled_vaf > 0.5
        tmp = self.X[self.flipped, :, 0].copy()
        self.X[self.flipped, :, 0] = self.X[self.flipped, :, 1]
        self.X[self.flipped, :, 1] = tmp


class ProbGermline(ReadCountUtils):
    r"""Compute the posterior probability of germline polymorphism from clonal sequencing data.

    Implements an EM algorithm that jointly estimates logistic annotation
    weights (:math:`\boldsymbol{\lambda}`, :math:`\boldsymbol{\beta}`) and a
    Beta-Binomial error concentration (:math:`\kappa`) to discriminate germline
    heterozygotes from somatic variants.

    The log-posterior for site k is:

    .. math::

       \log P(z_k = \text{het} \mid \mathbf{X}_k) \propto
           \log \sigma\!\left(\boldsymbol{\theta}_k^\top \boldsymbol{\lambda}\right)
           + \sum_{j=1}^{J} \log p_{\mathrm{BB}}\!\left(a_{kj} \mid n_{kj},\, \kappa\right)

    where :math:`\sigma` is the logistic function and
    :math:`p_{\mathrm{BB}}` is the Beta-Binomial PMF with mean
    :math:`\varepsilon` (sequencing error) under the somatic hypothesis.

    Parameters
    ----------
    X : numpy.ndarray
        Read-count array of shape (M, J, 2). ``X[:, :, 0]`` are reference
        read counts and ``X[:, :, 1]`` are alternative read counts.
        M = number of sites, J = number of clones.
    Theta : numpy.ndarray
        Site-level annotation matrix of shape (M, L).
    Phi : numpy.ndarray, optional
        Clone-level annotation array of shape (M, J, B). When provided,
        clone-specific beta weights are estimated in addition to lambda.
        Default is None.
    kappa : float, optional
        Initial concentration parameter for the Beta-Binomial error prior.
        Default is 100.0.
    mu : float, optional
        Fixed mean sequencing error rate used in the Beta-Binomial model.
        Default is 1e-3.
    """

    def __init__(
        self,
        X,
        Theta,
        Phi=None,
        kappa=100.0,
        mu=1e-3,
        het_conc=np.inf,
        het_mode="site",
    ):
        self.X = self.validate_X(X)
        self.M, self.J, _ = self.X.shape
        assert Theta.ndim == 2
        M, self.L = Theta.shape
        assert M == self.M
        self.Theta = Theta
        self.A = self.L  # backward-compat alias

        if Phi is not None:
            assert Phi.ndim == 3
            assert Phi.shape[0] == self.M and Phi.shape[1] == self.J
            self.Phi = Phi
            self.B = Phi.shape[2]
            self.Phi_bar = Phi.mean(axis=1)  # M x B clone-average
        else:
            self.Phi = None
            self.B = 0
            self.Phi_bar = None

        self.kappa = float(kappa)
        self.mu = float(mu)
        self.het_conc = float(het_conc)
        if het_mode not in ("site", "clone"):
            raise ValueError(f"het_mode must be 'site' or 'clone', got {het_mode!r}")
        self.het_mode = het_mode
        self._het_mode_code = 0 if het_mode == "site" else 1
        self.vaf = None
        self.logl_vaf = None

    def __str__(self):
        """Return a brief string representation of the object."""
        return f"pGermlineObj ({self.M} sites {self.J} clones {self.A} annotations)"

    def impute_anno(self, col_fill_values=None):
        """Impute missing annotation values using column-wise means.

        Replaces NaN entries in ``self.Theta`` in-place with the mean of the
        corresponding annotation column, computed over all non-missing sites.
        Columns that are entirely NaN (no observed values) are filled with 0.0
        and a warning is emitted; such columns carry no information and will be
        assigned zero weight by the optimizer.

        Parameters
        ----------
        col_fill_values : dict of {int: float}, optional
            Per-column fill values that override the column-wise mean for
            specific columns.  Keys are column indices into ``self.Theta``.

            This is important for population allele-frequency (AF) annotations
            where missingness is *informative*, not random.  A site absent from
            gnomAD was never observed at detectable frequency — direct evidence
            that the allele is rare.  By contrast, the column mean is computed
            only over sites *present* in the database, which skews toward common
            variants.  Imputing missing sites with that mean assigns them a
            "common germline het" prior, which is the opposite of what absence
            implies and collapses the annotation's discriminative power.

            Pass a floor value well below the minimum observed value (e.g.
            ``nanmin(col) - 2`` in log10 space, placing missing sites two orders
            of magnitude below the rarest in-DB entry) so that absent sites
            receive a low-AF prior consistent with their likely rarity.
        """
        assert self.Theta is not None
        col_means = np.nanmean(self.Theta, axis=0)
        all_nan_mask = np.isnan(col_means)
        self.all_nan_cols = set(int(c) for c in np.where(all_nan_mask)[0])
        for c in sorted(self.all_nan_cols):
            logger.warning(
                "Annotation column %d is entirely NaN (no observed values); "
                "filling with 0.0. This column will have no effect on the model. "
                "Check that the INFO field name in your config matches the VCF.",
                c,
            )
            col_means[c] = 0.0
        if col_fill_values:
            for col, val in col_fill_values.items():
                col_means[col] = val
        inds = np.where(np.isnan(self.Theta))
        self.Theta[inds] = np.take(col_means, inds[1])

    def reflect_af_annotations(self, col_indices, transform_names=None):
        """Reflect allele-frequency annotation columns for reoriented sites.

        For each site that was flipped by :meth:`reorient_to_minor_allele`,
        the annotation value is mapped AF → 1−AF so that it continues to
        describe the *minor* allele rather than the original ALT allele.
        Reflection is performed in the raw (pre-transform) space: the current
        value is inverted back to a raw AF, reflected, and the transform
        re-applied.  Sites with NaN annotation values are left untouched so
        that :meth:`impute_anno` can handle them after reflection.

        Must be called after :meth:`reorient_to_minor_allele` (which sets
        ``self.flipped``) and before :meth:`impute_anno`.

        Parameters
        ----------
        col_indices : list of int
            Column indices into ``self.Theta`` to reflect.
        transform_names : list of str or None, optional
            Transform name applied to each column — ``"log10"``, ``"sqrt"``,
            or ``None`` for raw (untransformed) AF values in [0, 1].  Must be
            the same length as ``col_indices``.  Default is all None.

        Raises
        ------
        RuntimeError
            If called before :meth:`reorient_to_minor_allele`.
        AssertionError
            If ``transform_names`` is provided but its length does not match
            ``col_indices``.
        """
        if not hasattr(self, "flipped"):
            raise RuntimeError(
                "reflect_af_annotations() requires self.flipped — "
                "call reorient_to_minor_allele() first."
            )
        if transform_names is None:
            transform_names = [None] * len(col_indices)
        assert len(transform_names) == len(col_indices), (
            f"transform_names length ({len(transform_names)}) must match "
            f"col_indices length ({len(col_indices)})"
        )
        for col, tname in zip(col_indices, transform_names):
            # Only reflect sites that were flipped AND have a finite annotation value.
            valid = self.flipped & np.isfinite(self.Theta[:, col])
            if not valid.any():
                continue
            vals = self.Theta[valid, col]
            # Invert transform → raw AF in [0, 1]
            if tname == "log10":
                raw_af = np.power(10.0, vals)
            elif tname == "sqrt":
                raw_af = vals**2
            else:
                raw_af = vals
            # Reflect: minor allele frequency of original ALT = 1 - AF
            reflected_raw = np.clip(1.0 - raw_af, 0.0, 1.0)
            # Re-apply transform
            if tname == "log10":
                reflected = np.log10(np.maximum(reflected_raw, 1e-10))
            elif tname == "sqrt":
                reflected = np.sqrt(reflected_raw)
            else:
                reflected = reflected_raw
            self.Theta[valid, col] = reflected

    def mle_vaf(self, naive=True, eps=1e-3, **kwargs):
        """Estimate the per-site MLE variant allele frequency from pooled clone reads.

        Results are stored in ``self.vaf`` (shape (M,)) and ``self.logl_vaf``
        (shape (M,)).

        Parameters
        ----------
        naive : bool, optional
            If True (default), uses the empirical proportion alt/(alt+ref).
            If False, optimises :func:`~poly_utils.var_loglik` via
            ``scipy.optimize.minimize_scalar``.
        eps : float, optional
            Sequencing error rate used in the likelihood. Default is 1e-3.
        **kwargs
            Forwarded to :func:`~poly_utils.var_loglik`.
        """
        mle_p = np.zeros(self.M)
        logll_p = np.zeros(self.M)
        if naive:
            for i in range(self.M):
                ax, rx = self.X[i, :, 1].sum(), self.X[i, :, 0].sum()
                mle_p[i] = ax / (ax + rx)
                logll_p[i] = var_loglik(ax, rx, f=mle_p[i], eps=eps)
        else:
            for i in range(self.M):
                ax, rx = self.X[i, :, 1].sum(), self.X[i, :, 0].sum()
                opt_res = minimize_scalar(
                    lambda p: -var_loglik(ax, rx, f=p, eps=eps),
                    bounds=(0.0, 1.0),
                )
                mle_p[i] = opt_res.x
                logll_p[i] = var_loglik(ax, rx, f=mle_p[i], eps=eps)
        self.vaf = mle_p
        self.logl_vaf = logll_p

    def loglik_ratio_het(self, **kwargs):
        r"""Compute the likelihood ratio statistic for each site.

        .. math::

           \Lambda_k = 2\bigl[\ell(\hat{p}_k) - \ell(0.5)\bigr]
           \;\overset{H_0}{\sim}\; \chi^2_1

        Under the null hypothesis that the site is a germline heterozygote
        (:math:`H_0 : p = 0.5`), :math:`\Lambda_k` is asymptotically
        chi-squared with 1 degree of freedom.

        Parameters
        ----------
        **kwargs
            Forwarded to :meth:`mle_vaf` (if VAF has not yet been computed)
            and to :func:`~poly_utils.loglik_ratio`.

        Returns
        -------
        numpy.ndarray
            LRT statistics of shape (M,).
        """
        if self.vaf is None:
            self.mle_vaf(**kwargs)
        llr = np.zeros(self.M)
        for i in range(self.M):
            llr[i] = loglik_ratio(
                ax=self.X[i, :, 1], rx=self.X[i, :, 0], alpha=2 * self.vaf[i], **kwargs
            )
        return llr

    def _compute_logit_phi(self, lambdas, betas):
        """Compute logit carrier probabilities for all sites and clones.

        logit(phi_jk) = Theta_k @ lambdas + Phi_jk @ betas.

        Parameters
        ----------
        lambdas : numpy.ndarray
            Site-level annotation weights, shape (L,).
        betas : numpy.ndarray or None
            Clone-level annotation weights, shape (B,). If None or empty,
            only the site term is used.

        Returns
        -------
        numpy.ndarray
            Contiguous float64 array of shape (M, J).
        """
        site = self.Theta @ lambdas  # (M,)
        if self.B > 0 and betas is not None and betas.size > 0:
            clone = np.einsum("mjb,b->mj", self.Phi, betas)  # (M, J)
            logit = site[:, None] + clone
        else:
            logit = np.broadcast_to(site[:, None], (self.M, self.J)).copy()
        return np.ascontiguousarray(logit, dtype=np.float64)

    def _compute_logit_pi(self, lambdas, betas):
        """Compute logit prior germline probabilities for all sites.

        logit(pi_k) = Theta_k @ lambdas + Phi_bar_k @ betas, where Phi_bar
        is the clone-average of the clone-level annotations.

        Parameters
        ----------
        lambdas : numpy.ndarray
            Site-level annotation weights, shape (L,).
        betas : numpy.ndarray or None
            Clone-level annotation weights, shape (B,).

        Returns
        -------
        numpy.ndarray
            Contiguous float64 array of shape (M,).
        """
        logit = self.Theta @ lambdas  # (M,)
        if self.B > 0 and betas is not None and betas.size > 0:
            logit = logit + self.Phi_bar @ betas
        return np.ascontiguousarray(logit, dtype=np.float64)

    def prior_poly(self, lambdas=np.array([0.0, 0.0], dtype="double")):
        r"""Compute the log prior probability of germline heterozygosity.

        Evaluates the logistic prior for all M sites:

        .. math::

           \log \pi_k = \log \sigma\!\left(\boldsymbol{\theta}_k^\top \boldsymbol{\lambda}\right)

        Parameters
        ----------
        lambdas : numpy.ndarray, optional
            Site-level annotation weights, shape (L,). Default is zeros.

        Returns
        -------
        numpy.ndarray
            Log prior probabilities of shape (M,), in (-inf, 0].
        """
        assert lambdas.size == self.L
        assert lambdas.ndim == 1
        logit_pi = self._compute_logit_pi(lambdas, np.zeros(self.B))
        return -np.log1p(np.exp(-logit_pi))  # log sigmoid — shape (M,)

    def post_prob_poly(
        self,
        lambdas=np.array([0.0, 0.0], dtype="double"),
        betas=None,
        kappa=None,
        **kwargs,
    ):
        r"""Compute the log posterior probability of germline heterozygosity for all sites.

        Evaluates :math:`\log P(z_k = \text{het} \mid \mathbf{X}_k)` for each
        of the M sites by combining the logistic prior with the Beta-Binomial
        likelihood ratio via Bayes' theorem.

        Parameters
        ----------
        lambdas : numpy.ndarray, optional
            Site-level annotation weights, shape (L,). Default is zeros.
        betas : numpy.ndarray or None, optional
            Clone-level annotation weights, shape (B,). None uses zeros.
        kappa : float or None, optional
            Beta-Binomial concentration parameter. None uses ``self.kappa``.
        **kwargs
            Accepted for interface compatibility; currently unused.

        Returns
        -------
        numpy.ndarray
            Log posterior probabilities of shape (M,), in (-inf, 0].
        """
        assert lambdas.size == self.L
        assert np.all(~np.isnan(lambdas))
        if betas is None:
            betas = np.zeros(self.B)
        if kappa is None:
            kappa = self.kappa

        logit_phi = self._compute_logit_phi(lambdas, betas)  # (M, J)
        logit_pi = self._compute_logit_pi(lambdas, betas)  # (M,)
        post_k = np.zeros(self.M)
        for k in range(self.M):
            post_k[k] = log_posterior_germline(
                ax=self.X[k, :, 1],
                rx=self.X[k, :, 0],
                logit_phi=logit_phi[k],
                logit_pi=logit_pi[k],
                mu=self.mu,
                kappa=kappa,
                het_conc=self.het_conc,
                het_mode=self._het_mode_code,
            )
        return post_k

    def est_vaf_CI(self, alpha=0.05, df=1, **kwargs):
        r"""Estimate per-site profile-likelihood confidence intervals for the VAF.

        Uses the Wilks approximation: the CI is the set of VAF values p for
        which the likelihood ratio falls within the chi-squared threshold:

        .. math::

           \widehat{\mathrm{CI}}_{1-\alpha} = \bigl\{p \in [0,1] :
               2\bigl[\ell(\hat{p}_k) - \ell(p)\bigr]
               \leq \chi^2_{1-\alpha,\,\mathrm{df}}\bigr\}

        Bounds are found via ``scipy.optimize.brentq``.

        Parameters
        ----------
        alpha : float, optional
            Significance level for the CI. Default is 0.05 (95% CI).
        df : int, optional
            Degrees of freedom for the chi-squared threshold. Default is 1.
        **kwargs
            Forwarded to :func:`~poly_utils.var_loglik`.

        Returns
        -------
        numpy.ndarray
            Array of shape (M, 3) with columns [lower_CI, MLE_VAF, upper_CI].
        """
        assert (alpha > 0) and (alpha < 1)
        assert df > 0
        if self.vaf is None:
            self.mle_vaf()
        ci_mle_p = np.zeros(shape=(self.M, 3))
        qval = chi2.ppf(1.0 - alpha, df=df)
        for i, v in enumerate(self.vaf):
            ax, rx = self.X[i, :, 1].sum(), self.X[i, :, 0].sum()
            wilks = lambda p: (
                2
                * (
                    var_loglik(ax, rx, f=v, **kwargs)
                    - var_loglik(ax, rx, f=p, **kwargs)
                )
            )  # noqa
            try:
                lower_CI = brentq(lambda x: wilks(x) - qval, 1e-6, v)
            except ValueError:
                lower_CI = 0.0
            try:
                upper_CI = brentq(lambda x: wilks(x) - qval, v, 1.0)
            except ValueError:
                upper_CI = 1.0
            ci_mle_p[i, 0] = lower_CI
            ci_mle_p[i, 1] = v
            ci_mle_p[i, 2] = upper_CI
        return ci_mle_p

    def est_germline_genotype(
        self,
        lambdas=None,
        betas=None,
        allele_freq=None,
        p_hom_alt=0.5,
    ):
        r"""Compute per-site log-posterior probabilities over germline genotypes {0/0, 0/1, 1/1}.

        Evaluates the joint binomial log-likelihood of clone read counts under
        each diploid genotype at the phylogenetic root, combined with a genotype
        prior, and returns the normalized log-posterior.  Because J clones
        contribute independently, genotype uncertainty decreases quickly with
        increasing J and per-clone depth — providing far more resolution than a
        single germline sample.  The 0/1 likelihood is identical to the
        :func:`~poly_utils.logprob_het` term used in :meth:`post_prob_poly`.

        Parameters
        ----------
        lambdas : numpy.ndarray or None, optional
            Site-level annotation weights, shape (L,).  Only used when
            ``allele_freq`` is None.  None uses zeros.
        betas : numpy.ndarray or None, optional
            Clone-level annotation weights, shape (B,).  Only used when
            ``allele_freq`` is None.  None uses zeros.
        allele_freq : numpy.ndarray or None, optional
            Per-site population allele frequencies, shape (M,), values in
            [0, 1].  When provided, the genotype prior follows Hardy-Weinberg
            equilibrium: P(0/0) = (1-p)^2, P(0/1) = 2p(1-p), P(1/1) = p^2.
            When None, the logistic annotation model supplies P(0/1) =
            sigma(Theta @ lambdas), and the remaining mass is split between
            0/0 and 1/1 according to ``p_hom_alt``.
        p_hom_alt : float, optional
            Fraction of the non-het prior mass assigned to 1/1 when
            ``allele_freq`` is None.  Must be strictly between 0 and 1.
            Default is 0.5 (symmetric split between 0/0 and 1/1).

        Returns
        -------
        numpy.ndarray
            Log-posterior probabilities of shape (M, 3), with columns
            [log P(0/0|data), log P(0/1|data), log P(1/1|data)], normalized
            so that logsumexp over columns equals 0 for every site.

        Raises
        ------
        ValueError
            If ``p_hom_alt`` is not strictly between 0 and 1.

        Notes
        -----
        The per-clone binomial log-likelihoods for genotype G at site k,
        summed across J clones (combinatorial coefficient omitted):

        .. math::

           \begin{aligned}
           \log P(\mathbf{X}_k \mid G = 0/0) &=
               \sum_j \bigl[a_j \log \varepsilon + r_j \log(1-\varepsilon)\bigr] \\
           \log P(\mathbf{X}_k \mid G = 0/1) &= \sum_j n_j \log 0.5 \\
           \log P(\mathbf{X}_k \mid G = 1/1) &=
               \sum_j \bigl[a_j \log(1-\varepsilon) + r_j \log \varepsilon\bigr]
           \end{aligned}

        where :math:`\varepsilon` = ``self.mu``, :math:`a_j` and :math:`r_j`
        are the alt and ref read counts for clone j, and
        :math:`n_j = a_j + r_j`.  Clones with zero coverage contribute zero
        to the sum and therefore carry no information.
        """
        if lambdas is None:
            lambdas = np.zeros(self.L)
        if betas is None:
            betas = np.zeros(self.B)
        if not (0.0 < p_hom_alt < 1.0):
            raise ValueError(
                f"p_hom_alt must be strictly between 0 and 1, got {p_hom_alt!r}"
            )

        eps = self.mu
        alt = self.X[:, :, 1].astype(np.float64)  # (M, J)
        ref = self.X[:, :, 0].astype(np.float64)  # (M, J)

        # Per-genotype log-likelihoods summed across clones (binomial kernel, no comb. term)
        log_lik = np.empty((self.M, 3))
        log_lik[:, 0] = np.sum(alt * np.log(eps) + ref * np.log(1.0 - eps), axis=1)
        log_lik[:, 1] = self._log_lik_het(alt, ref)
        log_lik[:, 2] = np.sum(alt * np.log(1.0 - eps) + ref * np.log(eps), axis=1)

        # Genotype prior
        if allele_freq is not None:
            allele_freq = np.asarray(allele_freq, dtype=np.float64)
            assert allele_freq.shape == (self.M,)
            p = np.clip(allele_freq, 1e-10, 1.0 - 1e-10)
            log_prior = np.column_stack(
                [
                    2.0 * np.log1p(-p),  # log (1-p)^2
                    np.log(2.0) + np.log(p) + np.log1p(-p),  # log 2p(1-p)
                    2.0 * np.log(p),  # log p^2
                ]
            )
        else:
            logit_pi = self._compute_logit_pi(lambdas, betas)  # (M,)
            log_pi_het = -np.log1p(np.exp(-logit_pi))  # log sigma
            log_pi_not_het = -np.log1p(np.exp(logit_pi))  # log(1 - sigma)
            log_prior = np.column_stack(
                [
                    log_pi_not_het + np.log(1.0 - p_hom_alt),
                    log_pi_het,
                    log_pi_not_het + np.log(p_hom_alt),
                ]
            )

        log_post_unnorm = log_prior + log_lik  # (M, 3)
        log_max = log_post_unnorm.max(axis=1, keepdims=True)
        log_norm = log_max + np.log(
            np.exp(log_post_unnorm - log_max).sum(axis=1, keepdims=True)
        )
        return log_post_unnorm - log_norm

    def complete_logll(
        self,
        lambdas=np.array([0.0, 0.0], dtype="double"),
        betas=None,
        kappa=None,
        **kwargs,
    ):
        r"""Compute the observed data log-likelihood summed over all M sites.

        Marginalises the latent germline indicator :math:`z_k` over each site:

        .. math::

           \mathcal{L}(\boldsymbol{\lambda}, \boldsymbol{\beta}, \kappa) =
               \sum_{k=1}^{M} \log P\!\left(A_k, R_k \mid
               \boldsymbol{\lambda}, \boldsymbol{\beta}, \kappa\right)

        Parameters
        ----------
        lambdas : numpy.ndarray, optional
            Site-level annotation weights, shape (L,). Default is zeros.
        betas : numpy.ndarray or None, optional
            Clone-level annotation weights, shape (B,). None uses zeros.
        kappa : float or None, optional
            Beta-Binomial concentration parameter. None uses ``self.kappa``.
        **kwargs
            Accepted for interface compatibility; currently unused.

        Returns
        -------
        float
            sum_k log P(A_k, R_k | lambdas, betas, kappa).
        """
        assert lambdas.size == self.L
        if betas is None:
            betas = np.zeros(self.B)
        if kappa is None:
            kappa = self.kappa
        logit_phi = self._compute_logit_phi(lambdas, betas)  # (M, J)
        logit_pi = self._compute_logit_pi(lambdas, betas)  # (M,)
        logll = 0.0
        for k in range(self.M):
            logll += observed_loglik_site(
                ax=self.X[k, :, 1],
                rx=self.X[k, :, 0],
                logit_phi=logit_phi[k],
                logit_pi=logit_pi[k],
                mu=self.mu,
                kappa=kappa,
                het_conc=self.het_conc,
                het_mode=self._het_mode_code,
            )
        return logll

    def naive_mle(self, algo="L-BFGS-B", **kwargs):
        """Direct MLE of site-level annotation weights with betas fixed at zero.

        Maximises the observed log-likelihood via ``scipy.optimize.minimize``.

        Parameters
        ----------
        algo : str, optional
            Scipy minimisation algorithm. One of ``"L-BFGS-B"``,
            ``"Powell"``, or ``"Nelder-Mead"``. Default is ``"L-BFGS-B"``.
        **kwargs
            Forwarded to ``scipy.optimize.minimize``.

        Returns
        -------
        numpy.ndarray
            MLE site-level annotation weights, shape (L,).
        """
        assert algo in ["L-BFGS-B", "Powell", "Nelder-Mead"]
        opt_res = minimize(
            lambda x: -self.complete_logll(lambdas=x),
            x0=np.zeros(self.L),
            method=algo,
            bounds=[(-20, 20) for _ in range(self.L)],
            **kwargs,
        )
        return opt_res.x

    # ------------------------------------------------------------------
    # EM algorithm (current model)
    # ------------------------------------------------------------------

    def _e_step(self, lambdas, betas, kappa):
        """Run the E-step and return site-level and clone-level responsibilities.

        Parameters
        ----------
        lambdas : numpy.ndarray
            Site-level annotation weights, shape (L,).
        betas : numpy.ndarray
            Clone-level annotation weights, shape (B,).
        kappa : float
            Beta-Binomial concentration parameter.

        Returns
        -------
        eta : numpy.ndarray
            Site-level posterior probabilities P(z_k = het | data), shape (M,).
        gammas : numpy.ndarray
            Clone-level carrier responsibilities, shape (M, J).
        """
        logit_phi = self._compute_logit_phi(lambdas, betas)  # (M, J) contiguous float64
        logit_pi = self._compute_logit_pi(lambdas, betas)  # (M,)
        eta = np.zeros(self.M, dtype=np.float64)
        gammas = np.zeros((self.M, self.J), dtype=np.float64)
        e_step_all(
            self.X,
            logit_phi,
            logit_pi,
            self.mu,
            kappa,
            eta,
            gammas,
            self.het_conc,
            self._het_mode_code,
        )
        return eta, gammas

    def _e_step_stats(self, lambdas, kappa, pair_index, work=None):
        r"""Run the E-step without storing clone responsibilities.

        Only valid without clone-level annotations (``B == 0``). Computes the
        same responsibilities as :meth:`_e_step` but returns them reduced to
        the two sums of ``gammas`` the M-steps use, so no (M, J) float array
        is allocated: ``G`` for :meth:`m_step_lambda_beta` (``gamma_sums``)
        and ``W`` for :meth:`_m_step_kappa` (``pair_weights``).

        Parameters
        ----------
        lambdas : numpy.ndarray
            Site-level annotation weights, shape (L,).
        kappa : float
            Beta-Binomial concentration parameter.
        pair_index : tuple
            Output of :func:`poly_utils.build_pair_index` for ``self.X``.
        work : dict, optional
            Buffers reused across EM iterations (filled on first use).

        Returns
        -------
        eta : numpy.ndarray
            Site-level posterior probabilities P(z_k = het | data), shape (M,).
        G : numpy.ndarray
            Per-site totals :math:`G_k = \sum_j \gamma_{kj}`, shape (M,).
        W : numpy.ndarray
            Per-read-pair weights :math:`W_s = \sum (1-\eta_k)(1-\gamma_{kj})`
            over the cells whose (alt, ref) counts equal pair s of
            ``pair_index``, shape (P,).
        """
        if self.B != 0:
            raise ValueError(
                "_e_step_stats requires no clone-level annotations (B == 0)"
            )
        dense, keys, pair_alt, pair_ref = pair_index
        work = {} if work is None else work
        if not work:
            T = max(1, int(max_threads()))
            work["W_thread"] = np.zeros((T, keys.shape[0]), dtype=np.float64)
            work["scratch"] = np.empty((T, 2 * self.J), dtype=np.float64)
        W_thread = work["W_thread"]
        W_thread.fill(0.0)
        logit_pi = self._compute_logit_pi(lambdas, None)
        eta = np.empty(self.M, dtype=np.float64)
        G = np.empty(self.M, dtype=np.float64)
        e_step_stats(
            self.X,
            logit_pi,
            self.mu,
            kappa,
            eta,
            G,
            dense,
            keys,
            W_thread,
            work["scratch"],
            self.het_conc,
            self._het_mode_code,
        )
        return eta, G, W_thread.sum(axis=0)

    def m_step_lambda_beta(
        self, eta, gammas, lambdas0, betas0, algo="L-BFGS-B", *, gamma_sums=None
    ):
        r"""Run the M-step to update annotation weights via weighted logistic regression.

        Maximises the EM lower bound Q with respect to
        (:math:`\boldsymbol{\lambda}`, :math:`\boldsymbol{\beta}`):

        .. math::

           Q(\boldsymbol{\lambda}, \boldsymbol{\beta}) =
               \sum_k \bigl[\eta_k \log \sigma(\pi_k)
                   + (1-\eta_k)\log(1-\sigma(\pi_k))\bigr]
               + \sum_k (1 - \eta_k) \sum_j
                   \bigl[\gamma_{kj} \log \sigma(\phi_{kj})
                   + (1-\gamma_{kj})\log(1-\sigma(\phi_{kj}))\bigr]

        The carrier indicator :math:`c_{kj}` exists only on the non-germline
        branch, and :math:`\gamma_{kj}` is conditional on :math:`z_k = 0`, so
        :math:`E[(1-z_k)c_{kj}] = (1-\eta_k)\gamma_{kj}`. Dropping the
        :math:`(1-\eta_k)` factor makes Q cease to minorise the observed
        log-likelihood and breaks the EM ascent guarantee.

        where :math:`\pi_k = \boldsymbol{\theta}_k^\top \boldsymbol{\lambda}`
        and :math:`\phi_{kj} = \boldsymbol{\theta}_k^\top \boldsymbol{\lambda}
        + \boldsymbol{\phi}_{kj}^\top \boldsymbol{\beta}`.
        Implemented by minimising :math:`-Q` via ``scipy.optimize.minimize``.

        Parameters
        ----------
        eta : numpy.ndarray
            Site-level responsibilities from the E-step, shape (M,).
        gammas : numpy.ndarray or None
            Clone-level responsibilities from the E-step, shape (M, J). May be
            None when ``gamma_sums`` is given.
        lambdas0 : numpy.ndarray
            Initial site-level annotation weights, shape (L,).
        betas0 : numpy.ndarray
            Initial clone-level annotation weights, shape (B,).
        algo : str, optional
            Scipy minimisation algorithm. Default is ``"L-BFGS-B"``.
        gamma_sums : numpy.ndarray or None, optional
            Per-site totals :math:`\sum_j \gamma_{kj}`, shape (M,), as returned
            by :meth:`_e_step_stats`. Without clone-level annotations these are
            all the M-step needs from ``gammas``, and they take precedence over
            it. Not accepted with clone-level annotations (``B > 0``).

        Returns
        -------
        lambdas : numpy.ndarray
            Updated site-level annotation weights, shape (L,).
        betas : numpy.ndarray
            Updated clone-level annotation weights, shape (B,).
        """
        params0 = np.concatenate([lambdas0, betas0])
        L, B = self.L, self.B
        M = self.M
        Theta = self.Theta  # (M, L)
        Phi = self.Phi  # (M, J, B) or None
        Phi_bar = self.Phi_bar  # (M, B) or None
        J = self.J
        # Carrier terms live on the non-germline branch only.
        w_site = 1.0 - eta  # (M,)
        # Memory: L-BFGS-B itself only keeps O(L + B) state; the (M, J)
        # cost is entirely in this objective, which runs ~40 times per
        # M-step. Both paths use log sigma(x) - log sigma(-x) = x, so
        #   g log sigma(x) + (1 - g) log sigma(-x) = g x + log sigma(-x).
        if B == 0:
            # logit_phi[k, j] = logit_pi[k] for every clone, so the clone
            # term depends on gammas only through G_k = sum_j gamma_kj:
            #   sum_j [...] = G_k x_k + J log sigma(-x_k).
            # O(M) per evaluation; gammas is read once, here.
            if gamma_sums is not None:
                G = gamma_sums
            elif gammas is not None:
                G = gammas.sum(axis=1)
            else:
                raise ValueError("need gammas or gamma_sums")
            wG = w_site * G  # (M,)
            # Combined site + clone weights on x_k and log sigma(-x_k).
            a_lin = eta + wG  # coefficient of x_k
            a_log = 1.0 + J * w_site  # coefficient of log sigma(-x_k)

            def neg_Q_and_grad(params):
                x = Theta @ params  # logit_pi, (M,)
                val = -(np.dot(a_lin, x) + np.dot(a_log, log_expit(-x))) / M
                # d/dx [a_lin x + a_log log sigma(-x)] = a_lin - a_log sigma(x)
                resid = a_lin - a_log * expit(x)
                grad_lam = -(Theta.T @ resid) / M
                return val, grad_lam

        else:
            if gammas is None or gamma_sums is not None:
                raise ValueError(
                    "clone-level annotations need the full (M, J) gammas, "
                    "not gamma_sums"
                )

            # Clone-level annotations: logit_phi is genuinely (M, J). Keep
            # two (M, J) work buffers alive (logit_phi and one scratch)
            # instead of the 5-6 temporaries of the naive expression.
            def neg_Q_and_grad(params):
                lam = params[:L]
                bet = params[L:]

                logit_pi = Theta @ lam + Phi_bar @ bet  # (M,)
                logit_phi = np.einsum("mjb,b->mj", Phi, bet)  # (M, J), new
                logit_phi += logit_pi[:, None]

                site_term = np.dot(eta, logit_pi) + log_expit(-logit_pi).sum()
                scratch = np.negative(logit_phi)  # (M, J)
                log_expit(scratch, out=scratch)
                per_site = np.einsum("mj,mj->m", gammas, logit_phi)
                per_site += scratch.sum(axis=1)
                clone_term = np.dot(w_site, per_site)
                val = -(site_term + clone_term) / M

                # Analytical gradient (avoids numerical differentiation at large M)
                resid_pi = eta - expit(logit_pi)  # (M,)
                resid_phi = expit(logit_phi, out=scratch)
                np.subtract(gammas, resid_phi, out=resid_phi)
                resid_phi *= w_site[:, None]  # w (gamma - sigma(phi)), (M, J)

                grad_lam = -Theta.T @ (resid_pi + resid_phi.sum(axis=1)) / M
                grad_bet = (
                    -(Phi_bar.T @ resid_pi + np.einsum("mj,mjb->b", resid_phi, Phi)) / M
                )
                return val, np.concatenate([grad_lam, grad_bet])

        bounds = [(-20.0, 20.0)] * (L + B)
        opt = minimize(
            neg_Q_and_grad,
            params0,
            method=algo,
            jac=True,
            bounds=bounds,
            options={"disp": False, "ftol": 1e-12, "gtol": 1e-7},
        )
        if not opt.success:
            logger.warning(
                "M-step optimizer (%s) did not converge: %s. "
                "Returning current iterate; weights may be unreliable. "
                "If all annotation lambdas are zero, check for all-NaN "
                "annotation columns (run impute_anno() first).",
                algo,
                opt.message,
            )
        return opt.x[:L], opt.x[L:]

    def _log_lik_het(self, alt, ref):
        """Compute the per-site heterozygote log-likelihood for all M sites.

        Mirrors the Cython het kernel used by :meth:`post_prob_poly`: a fixed
        p = 0.5 binomial when ``self.het_conc`` is infinite, otherwise a
        symmetric Beta(c/2, c/2) VAF prior integrated out either once per site
        (``het_mode="site"``) or once per clone (``het_mode="clone"``).

        Parameters
        ----------
        alt : numpy.ndarray
            Alternative read counts, shape (M, J).
        ref : numpy.ndarray
            Reference read counts, shape (M, J).

        Returns
        -------
        numpy.ndarray
            Heterozygote log-likelihoods of shape (M,), binomial coefficient
            omitted to match the somatic term.
        """
        n = alt + ref
        c = self.het_conc
        if not (c > 0.0 and c < 1e12):
            return np.sum(n * np.log(0.5), axis=1)
        h = 0.5 * c
        log_norm = gammaln(c) - 2.0 * gammaln(h)
        if self._het_mode_code == 0:
            a_tot, n_tot = alt.sum(axis=1), n.sum(axis=1)
            return (
                gammaln(a_tot + h)
                + gammaln(n_tot - a_tot + h)
                - gammaln(n_tot + c)
                + log_norm
            )
        return np.sum(
            gammaln(alt + h) + gammaln(ref + h) - gammaln(n + c) + log_norm,
            axis=1,
        )

    def _het_calibration_mask(
        self,
        method="window",
        vaf_window=(0.42, 0.58),
        eta_thresh=0.99,
        mask=None,
        lambdas=None,
        betas=None,
        kappa=None,
    ):
        """Select a high-purity set of germline heterozygotes for calibration.

        Both selections are label-free.  ``"window"`` keeps sites whose pooled
        minor-allele fraction falls in ``vaf_window``; because the window is
        symmetric about 0.5 it is invariant to
        :meth:`reorient_to_minor_allele`.  ``"twopass"`` runs one E-step under
        the current parameters and keeps sites with responsibility above
        ``eta_thresh``.

        The two use nearly disjoint information — read counts alone versus the
        fitted model — so agreement between the resulting estimates is a
        label-free check that the selection is pure enough (see
        :meth:`calibrate_het_conc`).

        Parameters
        ----------
        method : str, optional
            ``"window"`` or ``"twopass"``. Default is ``"window"``.
        vaf_window : tuple of float, optional
            Inclusive-exclusive bounds on the pooled minor-allele fraction for
            ``method="window"``. Default is ``(0.42, 0.58)``.
        eta_thresh : float, optional
            Responsibility cutoff for ``method="twopass"``. Default is 0.99.
        mask : numpy.ndarray or None, optional
            Optional boolean array of shape (M,) intersected with the
            selection — typically an external mappability filter such as
            ``MQ >= 59.5 & VQSLOD > 0``. None applies no extra filter.
        lambdas : numpy.ndarray or None, optional
            Site-level weights for the ``"twopass"`` E-step, shape (L,).
            None uses zeros (a neutral prior).
        betas : numpy.ndarray or None, optional
            Clone-level weights for the ``"twopass"`` E-step, shape (B,).
            None uses zeros.
        kappa : float or None, optional
            Concentration for the ``"twopass"`` E-step. None uses
            ``self.kappa``.

        Returns
        -------
        numpy.ndarray
            Boolean array of shape (M,) selecting the calibration set.

        Raises
        ------
        ValueError
            If ``method`` is not ``"window"`` or ``"twopass"``.
        """
        if method == "window":
            n = self.X[:, :, 0].sum(axis=1) + self.X[:, :, 1].sum(axis=1)
            frac = self.X[:, :, 1].sum(axis=1) / np.maximum(n, 1)
            sel = (frac > vaf_window[0]) & (frac < vaf_window[1]) & (n > 0)
        elif method == "twopass":
            lam = np.zeros(self.L) if lambdas is None else lambdas
            bet = np.zeros(self.B) if betas is None else betas
            eta, _ = self._e_step(lam, bet, self.kappa if kappa is None else kappa)
            sel = eta > eta_thresh
        else:
            raise ValueError(f"method must be 'window' or 'twopass', got {method!r}")
        if mask is not None:
            sel = sel & np.asarray(mask, dtype=bool)
        return sel

    def calibrate_het_conc(
        self,
        method="both",
        vaf_window=(0.42, 0.58),
        eta_thresh=0.99,
        mask=None,
        lambdas=None,
        betas=None,
        kappa=None,
        bracket=(0.5, 1e6),
        rel_tol=0.5,
        min_records=200,
    ):
        """Estimate the clone-level het VAF concentration without labels.

        Solves ``het_conc_score = 0`` with unit weight on a high-purity
        selection of heterozygotes and zero weight elsewhere.  Restricting to
        a hard-thresholded set is what separates this from
        :meth:`_m_step_het_conc`: the EM M-step spreads soft responsibility
        over every site, and the overdispersed non-germline majority drags the
        estimate down to a near-uniform VAF prior.

        Only the clone-level parameterisation is calibrated.  Selecting on the
        pooled allele fraction and then estimating the dispersion *of* that
        pooled fraction is circular, so a site-level concentration should be
        left at a fixed default rather than estimated this way.

        Parameters
        ----------
        method : str, optional
            ``"window"``, ``"twopass"``, or ``"both"``. ``"both"`` runs the two
            selections and returns their geometric mean, warning when they
            disagree by more than ``rel_tol``. Default is ``"both"``.
        vaf_window : tuple of float, optional
            Bounds on the pooled minor-allele fraction. Default (0.42, 0.58).
        eta_thresh : float, optional
            Responsibility cutoff for the ``"twopass"`` selection. Default 0.99.
        mask : numpy.ndarray or None, optional
            Optional boolean array of shape (M,) intersected with the
            selection, e.g. an external mappability filter.
        lambdas, betas, kappa
            Passed to :meth:`_het_calibration_mask` for ``"twopass"``.
        bracket : tuple of float, optional
            Bracketing interval for Brent's method. Default (0.5, 1e6).
        rel_tol : float, optional
            Maximum tolerated relative gap between the two estimates before a
            warning is raised. Default is 0.5 (50%).
        min_records : int, optional
            Minimum selected records required to attempt an estimate. Default
            is 200.

        Returns
        -------
        float
            Estimated concentration, or ``np.nan`` if no selection yielded a
            bracketed root.

        Warns
        -----
        UserWarning
            If a selection is too small, no root is bracketed, or the two
            selections disagree by more than ``rel_tol``.

        Notes
        -----
        The estimate is biased slightly high (tighter) by the VAF window, since
        the window truncates the dispersed tail.  The bias is small for the
        clone-level parameter because the selection acts on the pooled fraction
        while the parameter describes per-clone scatter, and it errs toward the
        conservative direction.
        """
        methods = ["window", "twopass"] if method == "both" else [method]
        ests = {}
        for m in methods:
            sel = self._het_calibration_mask(
                method=m,
                vaf_window=vaf_window,
                eta_thresh=eta_thresh,
                mask=mask,
                lambdas=lambdas,
                betas=betas,
                kappa=kappa,
            )
            if sel.sum() < min_records:
                warnings.warn(
                    f"calibrate_het_conc: selection '{m}' has only "
                    f"{int(sel.sum())} records (< {min_records}); skipping."
                )
                continue
            eta = sel.astype(np.float64)
            score_fn = lambda c: het_conc_score(self.X, eta, c, 1)
            lo, hi = bracket
            try:
                if score_fn(lo) * score_fn(hi) >= 0:
                    warnings.warn(
                        f"calibrate_het_conc: selection '{m}' did not bracket "
                        f"a root in [{lo}, {hi}]; skipping."
                    )
                    continue
                ests[m] = float(brentq(score_fn, lo, hi, xtol=1e-4, rtol=1e-8))
            except ValueError:
                warnings.warn(
                    f"calibrate_het_conc: root finding failed for selection "
                    f"'{m}'; skipping."
                )
        if not ests:
            return float("nan")
        vals = np.array(list(ests.values()))
        if len(vals) == 2:
            gap = abs(vals[0] - vals[1]) / min(vals)
            logger.info(
                "calibrate_het_conc: window=%.3f twopass=%.3f (relative gap %.3f)",
                ests.get("window", np.nan),
                ests.get("twopass", np.nan),
                gap,
            )
            if gap > rel_tol:
                warnings.warn(
                    f"calibrate_het_conc: the two selections disagree by "
                    f"{gap:.1%} (window={ests['window']:.2f}, "
                    f"twopass={ests['twopass']:.2f}), which suggests the "
                    f"calibration set is contaminated with non-heterozygotes."
                )
        return float(np.exp(np.mean(np.log(vals))))

    def _m_step_het_conc(self, eta):
        """Run the M-step to update the het VAF concentration c.

        The germline component enters the complete-data log-likelihood only
        through the site-level responsibilities, so ``c`` maximises
        ``sum_k eta_k * log P(A_k, R_k | het; c)``. Brent's method is applied
        to the analytic score over [1e-1, 1e6]; if no sign change is found the
        current value is kept, mirroring :meth:`_m_step_kappa`.

        Parameters
        ----------
        eta : numpy.ndarray
            Site-level responsibilities from the E-step, shape (M,).

        Returns
        -------
        float
            Updated concentration c, or the current value when the het
            component is a p = 0.5 point mass or no root is bracketed.
        """
        if not np.isfinite(self.het_conc):
            return self.het_conc
        score_fn = lambda c: het_conc_score(self.X, eta, c, self._het_mode_code)
        lo, hi = 1e-1, 1e6
        try:
            if score_fn(lo) * score_fn(hi) >= 0:
                return self.het_conc  # no sign change — keep current value
            c_hat = brentq(score_fn, lo, hi, xtol=1e-6, rtol=1e-6)
        except ValueError:
            c_hat = self.het_conc
        return float(c_hat)

    def _m_step_kappa(
        self, gammas, eta=None, kappa=None, *, pair_index=None, pair_weights=None
    ):
        """Run the M-step to update kappa via Brent's method on the score function.

        The score dQ/dkappa is evaluated by the Cython
        :func:`~poly_utils.kappa_score` function, weighted by (1 - eta_k) so
        that it maximises the true expected complete-data log-likelihood.
        Brent's method is applied over [1e-2, 1e6]. When the score does not
        change sign the objective is monotone in kappa across the bracket, so
        the constrained maximiser is whichever endpoint the score points
        toward; returning that endpoint keeps Q non-decreasing. Falling back
        to a stored default instead would break the EM ascent guarantee, since
        the default need not be the current iterate.

        Parameters
        ----------
        gammas : numpy.ndarray or None
            Clone-level responsibilities from the E-step, shape (M, J). May be
            None when ``pair_weights`` is given.
        eta : numpy.ndarray or None, optional
            Site-level responsibilities from the E-step, shape (M,). The
            Beta-Binomial error term only appears on the non-germline branch,
            so sites are weighted by (1 - eta_k). None reproduces the
            pre-correction behaviour and is retained only for comparison.
        kappa : float or None, optional
            The current kappa iterate, returned unchanged if no update can be
            made. None falls back to ``self.kappa``, which is only the current
            iterate when the caller keeps that attribute in sync.
        pair_index : tuple or None, optional
            Output of :func:`poly_utils.build_pair_index` for ``self.X``.
            Required with ``pair_weights``.
        pair_weights : numpy.ndarray or None, optional
            Per-read-pair weights from :meth:`_e_step_stats`, shape (P,). They
            already include the (1 - eta_k) factor, so ``eta`` is ignored, and
            the score is evaluated over the P distinct read pairs instead of
            all (M, J) cells. Takes precedence over ``gammas``.

        Returns
        -------
        float
            Updated concentration parameter kappa.
        """
        kappa_cur = float(self.kappa if kappa is None else kappa)
        eta_w = None if eta is None else np.ascontiguousarray(eta, dtype=np.float64)
        if pair_weights is not None:
            if pair_index is None:
                raise ValueError("pair_weights needs the matching pair_index")
            _, _, pair_alt, pair_ref = pair_index
            score_fn = lambda k: kappa_score_pairs(
                pair_alt, pair_ref, pair_weights, self.mu, k
            )
        elif gammas is None:
            raise ValueError("need gammas or pair_weights")
        else:
            score_fn = lambda k: kappa_score(self.X, gammas, self.mu, k, eta_w)
        lo, hi = 1e-2, 1e6
        try:
            score_lo, score_hi = score_fn(lo), score_fn(hi)
            if score_lo * score_hi >= 0:
                # Q is monotone in kappa over the bracket: take the endpoint it
                # increases toward, so this remains a valid (G)EM step.
                if score_hi > 0.0:
                    return hi
                if score_lo < 0.0:
                    return lo
                return kappa_cur
            kappa_hat = brentq(score_fn, lo, hi, xtol=1e-6, rtol=1e-6)
        except ValueError:
            kappa_hat = kappa_cur
        finally:
            # brentq keeps score_fn in a reference cycle that only the cyclic
            # GC frees, and score_fn's closure holds the (M, J) gammas. Without
            # this, every EM iteration's gammas outlived its iteration (memory
            # grew by one (M, J) array per iteration until a full collection).
            # Rebinding the captured names empties the closure cells.
            gammas = eta_w = pair_weights = None  # noqa: F841
        return float(kappa_hat)

    def em_algo(
        self,
        lambdas=None,
        betas=None,
        kappa=None,
        algo="L-BFGS-B",
        delta_logll=1e-4,
        max_iter=50,
        fit_het_conc=False,
        **kwargs,
    ):
        """Run the EM algorithm to jointly estimate (lambda, beta, kappa).

        Iterates E-step / M-step until the absolute change in observed
        log-likelihood falls below ``delta_logll``, as described in
        Eqs. 10-14.

        Parameters
        ----------
        lambdas : numpy.ndarray or None, optional
            Initial site-level annotation weights, shape (L,). None uses zeros.
        betas : numpy.ndarray or None, optional
            Initial clone-level annotation weights, shape (B,). None uses zeros.
        kappa : float or None, optional
            Initial Beta-Binomial concentration. None uses ``self.kappa``.
        algo : str, optional
            Scipy optimizer for the (lambda, beta) M-step. One of
            ``"L-BFGS-B"``, ``"Powell"``, or ``"Nelder-Mead"``.
            Default is ``"L-BFGS-B"``.
        delta_logll : float, optional
            Convergence threshold on the absolute change in observed
            log-likelihood between successive EM iterations. Default is 1e-4.
        max_iter : int, optional
            Maximum number of EM iterations before stopping regardless of
            convergence. Default is 50.
        fit_het_conc : bool, optional
            Whether to re-estimate the het VAF concentration ``self.het_conc``
            in each M-step. Default is False, which holds it at its initial
            value. Fitting it jointly with ``kappa`` is only weakly identified
            — both components can absorb the same read patterns — so the
            estimate tends to collapse towards a near-uniform VAF prior.
            No-op when the het component is a p = 0.5 point mass.
        **kwargs
            Currently unused; accepted for forward compatibility.

        Returns
        -------
        loglls : numpy.ndarray
            Observed log-likelihood trace, length = number of iterations + 1.
        lambdas_hat : numpy.ndarray
            Estimated site-level annotation weights, shape (L,).
        betas_hat : numpy.ndarray
            Estimated clone-level annotation weights, shape (B,).
        kappa_hat : float
            Estimated Beta-Binomial concentration parameter.
        """
        if lambdas is None:
            lambdas = np.zeros(self.L)
        if betas is None:
            betas = np.zeros(self.B)
        if kappa is None:
            kappa = self.kappa

        assert lambdas.size == self.L
        assert betas.size == self.B

        loglls = [self.complete_logll(lambdas=lambdas, betas=betas, kappa=kappa)]
        cur_delta = 1e9
        iteration = 0
        use_stats = self.B == 0
        pair_index = build_pair_index(self.X) if use_stats else None
        work = {}
        logger.info("EM iter %d  loglik=%.6f", iteration, loglls[-1])

        while cur_delta >= delta_logll:
            if iteration >= max_iter:
                warnings.warn(
                    f"EM did not converge within {max_iter} iterations "
                    f"(delta={cur_delta:.2e}). Returning current estimates."
                )
                break
            iteration += 1

            # E-step. Without clone-level annotations the M-steps only need
            # sums of gammas, so the (M, J) matrix is never stored.
            gammas = gamma_sums = pair_weights = None
            if use_stats:
                eta, gamma_sums, pair_weights = self._e_step_stats(
                    lambdas, kappa, pair_index, work
                )
            else:
                eta, gammas = self._e_step(lambdas, betas, kappa)

            # M-step: logistic weights
            lambdas, betas = self.m_step_lambda_beta(
                eta, gammas, lambdas, betas, algo=algo, gamma_sums=gamma_sums
            )

            # M-step: kappa (Brent on Cython score function)
            kappa = self._m_step_kappa(
                gammas,
                eta,
                kappa,
                pair_index=pair_index,
                pair_weights=pair_weights,
            )
            self.kappa = kappa  # keep object state in sync with the iterate

            # M-step: het VAF concentration (opt-in; see fit_het_conc)
            if fit_het_conc:
                self.het_conc = self._m_step_het_conc(eta)

            new_ll = self.complete_logll(lambdas=lambdas, betas=betas, kappa=kappa)
            prev_ll = loglls[-1]
            if new_ll < prev_ll - 1e-8:
                warnings.warn(
                    f"EM iter {iteration}: log-likelihood decreased by "
                    f"{prev_ll - new_ll:.4e} — possible numerical instability."
                )
            elif (
                new_ll > prev_ll + 1e-8
                and len(loglls) >= 2
                and loglls[-2] > prev_ll + 1e-8
            ):
                # Increased after a prior decrease: sign reversal indicates oscillation
                warnings.warn(
                    f"EM iter {iteration}: log-likelihood increased after a previous "
                    f"decrease — oscillation detected."
                )
            loglls.append(new_ll)
            cur_delta = abs(loglls[-1] - loglls[-2])
            logger.info(
                "EM iter %d  loglik=%.6f  delta=%.2e  kappa=%.4f  het_conc=%.4g",
                iteration,
                new_ll,
                cur_delta,
                kappa,
                self.het_conc,
            )

        if iteration < max_iter:
            logger.info(
                "EM converged in %d iterations  loglik=%.6f  kappa=%.4f",
                iteration,
                loglls[-1],
                kappa,
            )
        self.kappa = kappa
        return np.array(loglls), lambdas, betas, kappa


class MutectLOD(ReadCountUtils):
    """Compute per-site LOD scores following the Mutect / Cibulskis et al. model.

    Based on the somatic variant calling approach described in:
    Cibulskis et al., *Nature Biotechnology* (2013).
    https://doi.org/10.1038/nbt.2514

    Parameters
    ----------
    X : numpy.ndarray
        Read-count array of shape (M, J, 2). Only biallelic variants are
        supported (``X.shape[2]`` must equal 2).
    """

    def __init__(self, X):
        self.X = self.validate_X(X)
        self.M, self.J, _ = self.X.shape
        self.p_germline = None
        self.lod = None

    def lod_scores(self, q=30.0):
        r"""Compute per-site log-likelihoods under three VAF hypotheses.

        Populates ``self.lod`` with shape (M, 3), where each column is
        :math:`\ell(p) = \sum_j \bigl[a_j \log p_\varepsilon + r_j \log(1-p_\varepsilon)\bigr]`
        evaluated at:

        - column 0: :math:`p = 0` (no mutation)
        - column 1: :math:`p = \hat{p}` (MLE VAF)
        - column 2: :math:`p = 0.5` (germline heterozygote)

        Parameters
        ----------
        q : float, optional
            Phred-scaled base quality used to derive the error rate. Must be
            positive. Default is 30.0.
        """
        assert q > 0
        m = self.X.shape[0]
        ll_scores = np.zeros(shape=(m, 3))
        eps = 10 ** (-q / 10.0)
        assert (eps > 0) and (eps < 1)
        for i in range(m):
            alt_reads = self.X[i, :, 1].sum()
            ref_reads = self.X[i, :, 0].sum()
            mle_f = alt_reads / (alt_reads + ref_reads)
            ll_m0 = var_loglik(alt_reads, ref_reads, f=0.0, eps=eps)
            ll_mf = var_loglik(alt_reads, ref_reads, f=mle_f, eps=eps)
            ll_germline = var_loglik(alt_reads, ref_reads, f=0.5, eps=eps)
            ll_scores[i, 0] = ll_m0
            ll_scores[i, 1] = ll_mf
            ll_scores[i, 2] = ll_germline
        self.lod = ll_scores

    def est_germline_prior(self, anno):
        """Set per-site germline priors from a dbSNP-like annotation array.

        Parameters
        ----------
        anno : numpy.ndarray
            Binary or continuous annotation values, shape (M,).

        Raises
        ------
        NotImplementedError
            This method is not yet implemented.
        """
        assert anno.size == self.M
        self.p_germline = np.ones(self.M) * 5e-5
        # NOTE: we can set t
        raise NotImplementedError("Setting binary priors is not currently implemented")

    def lod_germline(self, p_somatic=3e-6, p_germline=0.095):
        r"""Compute the per-site LOD score for germline origin.

        .. math::

           \text{LOD}_\text{germ} = \frac{1}{\ln 10}
               \Bigl[\bigl(\ell(\hat{p}) + \ln p_\text{somatic}\bigr)
               - \bigl(\ell(0.5) + \ln p_\text{germline}\bigr)\Bigr]

        A positive score favours somatic origin; a negative value favours
        germline origin.

        Requires :meth:`lod_scores` to have been called first. Result is
        stored in ``self.lod_germline``, shape (M,).

        Parameters
        ----------
        p_somatic : float, optional
            Prior probability of somatic origin. Default is 3e-6.
        p_germline : float, optional
            Prior probability of germline origin. Default is 0.095.
        """
        assert self.lod is not None
        assert (p_somatic > 0) and (p_somatic < 1)
        assert (p_germline > 0) and (p_germline < 1)
        if self.p_germline is None:
            # NOTE: should have some kind of warning here ...
            self.p_germline = np.ones(self.M) * p_germline
        # NOTE: original var_loglik is in base e, so have to convert here ...
        lod_germline = (self.lod[:, 1] + np.log(p_somatic)) - (
            self.lod[:, 2] + np.log(self.p_germline)
        )
        lod_germline = lod_germline / np.log(10)
        self.lod_germline = lod_germline


class BetaOverdispersion(ReadCountUtils):
    r"""Estimate per-site overdispersion under the Beta-Binomial model.

    Implements the overdispersion test from Spencer-Chapman et al. by fitting
    the rho parameter of a Beta-Binomial distribution to the observed allele
    counts across clones.

    Based on the approach described in:
    Spencer Chapman et al., *Nature* (2021).
    https://doi.org/10.1038/s41586-021-03548-6

    The Beta-Binomial model places a Beta mixing distribution on the clone-level
    VAF :math:`p_{kj}`.  At each site k, the J clone read counts are drawn as:

    .. math::

       \begin{aligned}
       a_{kj} \mid p_{kj} &\sim \mathrm{Binomial}(n_{kj},\, p_{kj}) \\
       p_{kj} &\sim \mathrm{Beta}(\alpha_k,\, \beta_k)
       \end{aligned}

    where :math:`\alpha_k` and :math:`\beta_k` are reparameterised in terms of
    the pooled MLE VAF :math:`\hat{p}_k` and an overdispersion scalar
    :math:`\rho_k \in (0, 1)`:

    .. math::

       \alpha_k = \frac{\hat{p}_k\,(1 - \rho_k)}{\rho_k}, \qquad
       \beta_k  = \frac{(1 - \hat{p}_k)\,(1 - \rho_k)}{\rho_k}

    Under this parameterisation :math:`\mathbb{E}[p_{kj}] = \hat{p}_k` and
    :math:`\mathrm{Var}[p_{kj}] = \hat{p}_k(1-\hat{p}_k)\rho_k`, so
    :math:`\rho_k \to 0` recovers the Binomial limit and large :math:`\rho_k`
    indicates strong overdispersion (somatic or sub-clonal signal).

    Parameters
    ----------
    X : numpy.ndarray
        Read-count array of shape (M, J, 2). Only biallelic variants are
        supported (``X.shape[2]`` must equal 2).
    """

    def __init__(self, X):
        self.X = self.validate_X(X)
        self.M, self.J, _ = self.X.shape

    def estimate_rhos(self):
        r"""Estimate the per-site overdispersion parameter rho.

        For each site k, :math:`\hat{p}_k` is computed from pooled read counts
        and then :math:`\rho_k` is found by maximising the marginalised
        Beta-Binomial log-likelihood:

        .. math::

           \hat{\rho}_k = \operatorname*{arg\,max}_{\rho \in (0,1)}
               \sum_{j=1}^{J} \log p_{\mathrm{BB}}\!\left(a_{kj} \mid n_{kj},\,
               \frac{\hat{p}_k(1-\rho)}{\rho},\,
               \frac{(1-\hat{p}_k)(1-\rho)}{\rho}\right)

        where :math:`p_{\mathrm{BB}}` is the Beta-Binomial PMF.  Optimisation
        is performed via ``scipy.optimize.minimize_scalar`` on :math:`(0, 1)`.

        Returns
        -------
        numpy.ndarray
            Per-site MLE overdispersion values :math:`\hat{\rho}`, shape (M,).
        """
        m = self.X.shape[0]
        rhos = np.zeros(m)
        for i in range(m):
            phat = self.X[i, :, 1].sum() / self.X[i, :, :].sum()
            alt_reads = self.X[i, :, 1]
            ref_reads = self.X[i, :, 0]
            opt_rho = minimize_scalar(
                lambda x: (
                    -sum_log_betabinom(
                        alt_reads,
                        ref_reads,
                        phat * (1 - x) / x,
                        (1.0 - phat) * (1 - x) / x,
                    )
                ),
                bounds=(1e-20, 1 - 1e-20),
            ).x
            rhos[i] = opt_rho
        return rhos


class ClonalSim:
    """Simulate clonal sequencing data with germline and somatic variants.

    Generates a synthetic dataset containing a germline sample and a set of
    clonal samples, complete with germline heterozygotes, somatic mutations
    placed on a neutral coalescent genealogy, and realistic read counts.
    Output can be written as a VCF file suitable for use with the CLI.

    Parameters
    ----------
    seq_len : float or int, optional
        Simulated genome length in base-pairs. Default is 1e7.
    n_clones : int, optional
        Number of clonal samples to simulate. Must be > 1. Default is 10.
    """

    def __init__(self, seq_len=1e7, n_clones=10):
        """Initialize the ClonalSim object."""
        assert seq_len > 0
        assert n_clones > 1
        assert isinstance(n_clones, int)
        assert isinstance(seq_len, float) or isinstance(seq_len, int)
        self.seq_len = seq_len
        self.K = None
        self.J = n_clones
        self.genealogy = None

    def simulate_germline(
        self,
        afs=[0.31699444395046117, 6.067159920986527],
        het_rate=1e-3,
        mean_coverage=15.0,
        sd_coverage=5.0,
        mut_rate=1.2e-8,
        q=30,
        seed=42,
    ):
        r"""Simulate germline heterozygotes and de-novo mutations for the germline sample.

        The number of heterozygous sites and population allele frequencies are
        drawn from:

        .. math::

           K \sim \mathrm{Poisson}(L \cdot \theta_\text{het}),
           \quad p_k \sim \mathrm{Beta}(1 + a,\, 1 + b)

        where :math:`L` is the genome length, :math:`\theta_\text{het}` is
        the heterozygosity rate, and :math:`(a, b)` are the Beta shape
        parameters from ``afs``.  Read counts are then drawn under a Normal
        coverage model with Binomial sampling at :math:`p = 0.5`.
        Populates ``self.germline_muts``, ``self.germline_af``,
        ``self.germline_alt_reads``, ``self.germline_tot_reads``, and
        ``self.germline_pl``.

        Parameters
        ----------
        afs : list of float, optional
            Shape parameters [a, b] of the Beta prior on allele frequencies in
            the external population. Default is [0.317, 6.067].
        het_rate : float, optional
            Expected heterozygous site density per base-pair. Default is 1e-3.
        mean_coverage : float, optional
            Mean sequencing coverage for the germline sample. Default is 15.0.
        sd_coverage : float, optional
            Standard deviation of sequencing coverage. Default is 5.0.
        mut_rate : float, optional
            De-novo mutation rate per base-pair. Default is 1.2e-8.
        q : int, optional
            Phred-scaled read quality used for genotype likelihood computation.
            Default is 30.
        seed : int, optional
            Random seed for reproducibility. Default is 42.

        Raises
        ------
        ValueError
            If no heterozygous sites are simulated (increase ``het_rate`` or
            ``seq_len``).
        """
        assert mean_coverage > 0
        assert sd_coverage > 0
        assert mut_rate > 0
        assert seed > 0
        np.random.seed(seed)
        # Estimate the number of heterozygotes per-bp as a Poisson random variable
        n_hets = poisson.rvs(mu=self.seq_len * het_rate)
        if n_hets == 0:
            raise ValueError("No heterozygotes simulated!")
        # Simulate the total number of heterozygous sites
        if afs is None:
            # Draw from a uniform beta prior + single-het observation posterior distribution
            ps = beta.rvs(1 + 1, 1 + 1, size=n_hets)
        elif len(afs) == 2:
            # Draw from the posterior distribution of single heterozygotes ...
            ps = beta.rvs(1 + afs[0], 1 + afs[1], size=n_hets)
        else:
            raise ValueError("Format / Type for AFS is incorrect!")
        # simulate some denovo mutations
        denovo_muts = poisson.rvs(mu=self.seq_len * mut_rate)
        # Assign positions, afs categories
        tot_muts = n_hets + denovo_muts
        mut_pos = uniform.rvs(loc=0, scale=self.seq_len, size=tot_muts)
        mut_af = np.zeros(tot_muts)
        mut_af[:n_hets] = ps
        mut_tot_reads = np.zeros(tot_muts, dtype=int)
        mut_alt_reads = np.zeros(tot_muts, dtype=int)
        mut_pl = np.zeros(shape=(tot_muts, 3))
        # Sample the total number of reads approximately from a normal distribution
        mut_tot_reads = np.round(
            norm.rvs(loc=mean_coverage, scale=sd_coverage, size=tot_muts)
        ).astype(int)
        mut_tot_reads[mut_tot_reads <= 0] = 0
        mut_alt_reads = binom.rvs(n=mut_tot_reads, p=0.5)
        mut_pl = np.empty((tot_muts, 3))
        geno_loglik_2d(
            mut_alt_reads.reshape(-1, 1),
            mut_tot_reads.reshape(-1, 1),
            mut_pl[:, np.newaxis, :],
            q,
        )
        # Set all of the simulation object definitions for germline polymophism ...
        self.n_germline_poly = tot_muts
        self.n_denovo_muts = denovo_muts
        self.germline_muts = mut_pos
        self.germline_af = mut_af
        self.germline_tot_reads = mut_tot_reads
        self.germline_alt_reads = mut_alt_reads
        self.germline_pl = mut_pl

    def simulate_clone_genealogy(self, age=45, seed=42):
        """Simulate a somatic genealogy for the clonal samples under a neutral coalescent.

        Uses msprime to simulate a single-locus genealogy for ``n_clones``
        haploid samples. Branch lengths are later rescaled by ``age`` when
        simulating somatic mutations. Populates ``self.genealogy``.

        Parameters
        ----------
        age : int, optional
            Age of the individual at time of sampling (years). Used to rescale
            coalescent branch lengths. Default is 45.
        seed : int, optional
            Random seed forwarded to msprime. Default is 42.
        """
        assert age > 0.0
        assert self.J > 1
        assert seed > 0
        # This simulates a single locus genealogy for clones from a given age
        # NOTE: this is under Ne = 1.0 so we can rescale the branch-lengths accordingly ...
        ts = msprime.sim_ancestry(samples=self.J, ploidy=1, random_seed=42)
        self.genealogy = ts.at(0.0)

    def sim_somatic_mutations(
        self, age=45, mut_rate=5e-9, mean_coverage=15.0, sd_coverage=5.0, q=30, seed=42
    ):
        r"""Simulate somatic mutations on branches of the clonal genealogy.

        For each branch e with length :math:`\ell_e`, the number of mutations
        is drawn as:

        .. math::

           N_e \sim \mathrm{Poisson}\!\left(
               \ell_e \cdot \frac{\text{age}}{h} \cdot L \cdot \mu_\text{som}
           \right)

        where :math:`h` is the tree height (used to rescale coalescent branch
        lengths to years), :math:`L` is the genome length, and
        :math:`\mu_\text{som}` is the per-base-pair per-year somatic mutation
        rate.  Traverses each branch of ``self.genealogy`` and assigns read
        counts to all leaf clones that descend from the mutated branch. Populates
        ``self.somatic_muts``, ``self.somatic_alt_reads``,
        ``self.somatic_tot_reads``, and ``self.somatic_mut_pl``.

        Parameters
        ----------
        age : int, optional
            Age of the individual in years, used to rescale branch lengths.
            Default is 45.
        mut_rate : float, optional
            Somatic mutation rate in mutations per base-pair per year (diploid
            rate). Default is 5e-9.
        mean_coverage : float, optional
            Mean sequencing coverage per clone. Default is 15.0.
        sd_coverage : float, optional
            Standard deviation of sequencing coverage. Default is 5.0.
        q : int, optional
            Phred-scaled read quality for genotype likelihood computation.
            Default is 30.
        seed : int, optional
            Random seed for reproducibility. Default is 42.
        """
        assert self.genealogy is not None
        assert age > 0.0
        assert mut_rate > 0.0
        assert seed > 0
        assert mean_coverage > 0.0
        assert sd_coverage > 0.0
        assert q > 0
        np.random.seed(seed)
        # Strong check that the appropriate number of leaves are available ...
        assert self.genealogy.num_samples(self.genealogy.root) == self.J
        # Obtain the height of the tree and set as the age
        # NOTE: this is a little improper as the somatic lineages
        #    may have coalesced well before the actual age of the sample
        g_height = self.genealogy.time(self.genealogy.root)
        scale_factor = age / g_height
        # Iterate through the branches of the genealogy
        n_somatic_mut = 0
        mut_pos = []
        mut_af = []
        mut_tot_reads = []
        mut_alt_reads = []
        for n in self.genealogy.nodes():
            # Get the branch-length and simulate the number of mutations on this branch
            bl = self.genealogy.branch_length(n)
            e_mut = bl * scale_factor * self.seq_len * mut_rate
            n_mut = poisson.rvs(mu=e_mut)
            if n_mut > 0:
                n_somatic_mut += n_mut
                leaves = np.array([lv for lv in self.genealogy.leaves(n)])
                for _ in range(n_mut):
                    # Sample the position of the variant ...
                    cur_pos = uniform.rvs(loc=0, scale=self.seq_len)
                    # Sample total read-counts for the somatic mutations ...
                    cur_tot_reads = np.round(
                        norm.rvs(loc=mean_coverage, scale=sd_coverage, size=self.J)
                    ).astype(int)
                    cur_tot_reads[cur_tot_reads <= 0] = 0
                    cur_alt_reads = np.zeros(self.J, dtype=int)
                    for lv in leaves:
                        # NOTE: in this simulation all somatic mutations are heterozygotes?
                        cur_alt_reads[lv] = binom.rvs(n=cur_tot_reads[lv], p=0.5)
                    mut_pos.append(cur_pos)
                    mut_af.append(0.0)
                    mut_tot_reads.append(cur_tot_reads)
                    mut_alt_reads.append(cur_alt_reads)
        mut_pos = np.array(mut_pos)
        mut_af = np.array(mut_af)
        if len(mut_tot_reads) > 0:
            mut_tot_reads = np.vstack(mut_tot_reads)
            mut_alt_reads = np.vstack(mut_alt_reads)
        else:
            mut_tot_reads = np.zeros(self.J)
            mut_alt_reads = np.zeros(self.J)
        self.n_somatic_mut = n_somatic_mut
        self.somatic_muts = mut_pos
        self.somatic_af = mut_af
        self.somatic_tot_reads = mut_tot_reads
        self.somatic_alt_reads = mut_alt_reads
        # If there are somatic mutations - estimate the pl field & add to the germline sample as ref ...
        if self.n_somatic_mut > 0:
            somatic_mut_pl = np.empty((n_somatic_mut, self.J, 3))
            geno_loglik_2d(
                self.somatic_alt_reads, self.somatic_tot_reads, somatic_mut_pl, q
            )
            self.somatic_mut_pl = somatic_mut_pl

    def simulate_clonal_germline_muts(
        self, mean_coverage=15.0, sd_coverage=5.0, q=30, seed=42
    ):
        """Simulate germline heterozygote read counts across all clonal samples.

        For each germline site, draws per-clone coverage from a Normal
        distribution and alt counts from a Binomial(p=0.5) distribution.
        Populates ``self.germline_clone_tot_reads``,
        ``self.germline_clone_alt_reads``, and ``self.germline_clone_pl``.

        Parameters
        ----------
        mean_coverage : float, optional
            Mean sequencing coverage per clone. Default is 15.0.
        sd_coverage : float, optional
            Standard deviation of sequencing coverage. Default is 5.0.
        q : int, optional
            Phred-scaled read quality for genotype likelihood computation.
            Default is 30.
        seed : int, optional
            Random seed for reproducibility. Default is 42.
        """
        assert mean_coverage > 0
        assert sd_coverage > 0
        assert q > 0
        assert seed > 0
        assert self.n_germline_poly > 0
        assert self.J > 1
        np.random.seed(seed)
        germline_clone_tot_reads = np.zeros(
            shape=(self.n_germline_poly, self.J), dtype=int
        )
        germline_clone_alt_reads = np.zeros(
            shape=(self.n_germline_poly, self.J), dtype=int
        )
        germline_clone_pl = np.zeros(shape=(self.n_germline_poly, self.J, 3))
        # Can we make these slightly faster?
        germline_clone_tot_reads = (
            np.round(
                norm.rvs(
                    loc=mean_coverage,
                    scale=sd_coverage,
                    size=int(self.J * self.n_germline_poly),
                )
            )
            .astype(int)
            .reshape((self.n_germline_poly, self.J))
        )
        germline_clone_tot_reads[germline_clone_tot_reads <= 0] = 0
        germline_clone_alt_reads = binom.rvs(n=germline_clone_tot_reads, p=0.5)
        geno_loglik_2d(
            germline_clone_alt_reads, germline_clone_tot_reads, germline_clone_pl, q
        )
        # Store the clonal genotypes below ...
        self.germline_clone_tot_reads = germline_clone_tot_reads
        self.germline_clone_alt_reads = germline_clone_alt_reads
        self.germline_clone_pl = germline_clone_pl

    def simulate_germline_somatic_muts(
        self, mean_coverage=15.0, sd_coverage=5.0, q=30, eps=1e-2, seed=42
    ):
        """Simulate read counts for somatic mutations as seen in the germline sample.

        Draws coverage from a Normal distribution and alt counts from a
        Binomial(p=``eps``) distribution (the germline sample should show only
        error-level alt reads at somatic sites). Populates
        ``self.germline_somatic_tot_reads``, ``self.germline_somatic_alt_reads``,
        and ``self.germline_somatic_pl``.

        Parameters
        ----------
        mean_coverage : float, optional
            Mean sequencing coverage for the germline sample. Default is 15.0.
        sd_coverage : float, optional
            Standard deviation of sequencing coverage. Default is 5.0.
        q : int, optional
            Phred-scaled read quality. Default is 30.
        eps : float, optional
            Error rate used to simulate alt read counts at somatic sites in the
            germline. Default is 1e-2.
        seed : int, optional
            Random seed for reproducibility. Default is 42.
        """
        assert self.n_somatic_mut >= 0
        assert mean_coverage > 0
        assert sd_coverage > 0
        assert q > 0
        assert seed > 0
        assert eps > 0
        np.random.seed(seed)
        somatic_tot_reads = np.round(
            norm.rvs(loc=mean_coverage, scale=sd_coverage, size=self.n_somatic_mut)
        ).astype(int)
        somatic_tot_reads[somatic_tot_reads <= 0] = 0
        somatic_alt_reads = binom.rvs(n=somatic_tot_reads, p=eps).astype(int)
        somatic_pl = np.empty((self.n_somatic_mut, 3))
        geno_loglik_2d(
            somatic_alt_reads.reshape(-1, 1),
            somatic_tot_reads.reshape(-1, 1),
            somatic_pl[:, np.newaxis, :],
            q,
        )
        self.germline_somatic_tot_reads = somatic_tot_reads
        self.germline_somatic_alt_reads = somatic_alt_reads
        self.germline_somatic_pl = somatic_pl

    def create_read_matrix(self):
        """Build a read-count matrix from the simulated somatic and germline data.

        Stacks somatic sites above germline sites to produce a combined
        array. Each entry stores [ref_reads, alt_reads] per clone.

        Returns
        -------
        numpy.ndarray
            Integer read-count array of shape (M_somatic + M_germline, J, 2),
            where the last dimension is [ref_reads, alt_reads].
        """
        X_somatic = np.stack(
            [self.somatic_tot_reads - self.somatic_alt_reads, self.somatic_alt_reads],
            axis=-1,
        )
        X_germline = np.stack(
            [
                self.germline_clone_tot_reads - self.germline_clone_alt_reads,
                self.germline_clone_alt_reads,
            ],
            axis=-1,
        )
        # Is this the correct stack?
        X = np.vstack([X_somatic, X_germline])
        M, J, L = X.shape
        assert J == self.J
        assert L == 2
        return X

    def create_gt_string(self, alt_reads=0, tot_reads=0, pl=np.array([0, 0, 0])):
        """Format read counts and genotype likelihoods as a VCF genotype field string.

        Determines the GT call from the read counts, formats AD, DP, GQ,
        and PL fields, and returns them as a colon-delimited string.

        Parameters
        ----------
        alt_reads : int, optional
            Number of alternative allele reads. Default is 0.
        tot_reads : int, optional
            Total read depth. Default is 0.
        pl : numpy.ndarray, optional
            Phred-scaled genotype likelihoods [PL(0/0), PL(0/1), PL(1/1)].
            Default is [0, 0, 0].

        Returns
        -------
        gt_str : str
            Full VCF FORMAT field string in GT:AD:DP:GQ:PL format.
        gt : int
            Integer genotype call (0 = hom-ref, 1 = het).
        an : int
            Allele number contribution (0 if missing, 2 otherwise).
        tot_reads : int
            Total read depth.
        gq : float
            Genotype quality (second-lowest minus lowest PL value).
        """
        assert pl.size > 1
        gt_str = "0/0"
        gt = 0
        an = 2
        if tot_reads >= 4 and alt_reads > 1:
            gt_str = "0/1"
            gt = 1
        if tot_reads < 2:
            gt_str = "./."
            an = 0
        if not np.all(np.isfinite(pl)):
            pl = np.zeros(pl.size)
        ad_str = f"{tot_reads - alt_reads},{alt_reads}"
        dp_str = f"{tot_reads}"
        pl_str = ",".join([str(int(p)) for p in pl])
        gq = np.sort(pl)[1] - np.sort(pl)[0]
        gq_str = f"{int(gq)}"
        return f"{gt_str}:{ad_str}:{dp_str}:{gq_str}:{pl_str}", gt, an, tot_reads, gq

    def write_vcf(self, out=None):
        """Write the simulated variants to a VCF file.

        Produces a VCFv4.2 file containing one germline sample (``Agermline``)
        followed by J clonal samples (``Aclone0`` … ``AcloneN``). Germline
        heterozygotes are written first, then somatic variants. The INFO
        field includes AC, AF, AN, DP, ExternalAF, and SM (somatic indicator).

        Parameters
        ----------
        out : str
            Output file path. Must be writable.
        """
        vcf_header = f"""##fileformat=VCFv4.2
##FILTER=<ID=PASS,Description="All filters passed">
##ALT=<ID=NON_REF,Description="Represents any possible alternative allele not already represented at this location by REF and ALT">
##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths for the ref and alt alleles in the order listed">
##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Approximate read depth.">
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
##FORMAT=<ID=PL,Number=G,Type=Integer,Description="Normalized, Phred-scaled likelihoods for genotypes as defined in the VCF specification">
##FORMAT=<ID=GQ,Number=1,Type=Integer,Description="Genotype Quality">
##INFO=<ID=AC,Number=A,Type=Integer,Description="Allele count in genotypes, for each ALT allele, in the same order as listed">
##INFO=<ID=AF,Number=A,Type=Float,Description="Allele Frequency, for each ALT allele, in the same order as listed">
##INFO=<ID=ExternalAF,Number=A,Type=Float,Description="Global Allele Frequency, for each ALT allele, from external population reference">
##INFO=<ID=AN,Number=1,Type=Integer,Description="Total number of alleles in called genotypes">
##INFO=<ID=DP,Number=1,Type=Integer,Description="Approximate read depth some reads may have been filtered">
##INFO=<ID=SM,Number=1,Type=Integer,Description="Somatic mutation indicator.">
##contig=<ID=chr1,length={int(self.seq_len)}>
"""
        sample_header = (
            "\t".join(
                [
                    "#CHROM",
                    "POS",
                    "ID",
                    "REF",
                    "ALT",
                    "QUAL",
                    "FILTER",
                    "INFO",
                    "FORMAT",
                ]
                + ["Agermline"]
                + [f"Aclone{i}" for i in range(self.J)]
            )
            + "\n"
        )
        germline_var_strings = []
        cur_ref = "A"
        cur_alt = "T"
        cur_chrom = "chr1"
        # 1. Create strings for the germline mutations
        for i in range(self.n_germline_poly):
            cur_nalt = 0
            cur_nonmissing = 0
            cur_dp = []
            tot_gq = 0.0
            cur_pos = int(self.germline_muts[i])
            germline_alt_reads = self.germline_alt_reads[i]
            germline_tot_reads = self.germline_tot_reads[i]
            germline_pl = self.germline_pl[i, :]
            germline_str, gt, an, dp, gq = self.create_gt_string(
                germline_alt_reads, germline_tot_reads, germline_pl
            )
            cur_nalt += gt
            cur_nonmissing += an
            cur_dp.append(dp)
            external_af = self.germline_af[i]
            # Now creating the strings for germline variants in the somatic clones
            clone_gt_str = []
            for j in range(self.J):
                somatic_alt_reads = self.germline_clone_alt_reads[i, j]
                somatic_tot_reads = self.germline_clone_tot_reads[i, j]
                somatic_pl = self.germline_clone_pl[i, j, :]
                somatic_str, gt, an, dp, gq = self.create_gt_string(
                    somatic_alt_reads, somatic_tot_reads, somatic_pl
                )
                clone_gt_str.append(somatic_str)
                cur_nalt += gt
                cur_nonmissing += an
                tot_gq += gq
                cur_dp.append(dp)
            # Setting the info string here ...
            info_str = f"AC={cur_nalt};AF={cur_nalt / cur_nonmissing};AN={cur_nonmissing};DP={np.mean(cur_dp)};ExternalAF={external_af};SM=0"
            # Collapsing all of this into string output for this VCF record ...
            cur_var_str = (
                "\t".join(
                    [
                        cur_chrom,
                        str(cur_pos),
                        f"{cur_chrom}:{str(cur_pos)}:{cur_ref}:{cur_alt}",
                        cur_ref,
                        cur_alt,
                        str(tot_gq / (self.J + 1.0)),
                        "PASS",
                        info_str,
                        "GT:AD:DP:GQ:PL",
                        germline_str,
                    ]
                    + clone_gt_str
                )
                + "\n"
            )
            germline_var_strings.append(cur_var_str)
        # Create the same thing for the somatic mutations...
        somatic_var_strings = []
        for i in range(self.n_somatic_mut):
            cur_nalt = 0
            cur_nonmissing = 0
            tot_gq = 0.0
            cur_dp = []
            cur_pos = int(self.somatic_muts[i])
            germline_alt_reads = self.germline_somatic_alt_reads[i]
            germline_tot_reads = self.germline_somatic_tot_reads[i]
            germline_pl = self.germline_somatic_pl[i, :]
            germline_str, gt, an, dp, gq = self.create_gt_string(
                germline_alt_reads, germline_tot_reads, germline_pl
            )
            cur_nalt += gt
            cur_nonmissing += an
            tot_gq += gq
            cur_dp.append(dp)
            # Now creating the strings for germline variants in the somatic clones
            clone_gt_str = []
            external_af = self.somatic_af[i]
            for j in range(self.J):
                somatic_alt_reads = self.somatic_alt_reads[i, j]
                somatic_tot_reads = self.somatic_tot_reads[i, j]
                somatic_pl = self.somatic_mut_pl[i, j, :]
                somatic_str, gt, an, dp, gq = self.create_gt_string(
                    somatic_alt_reads, somatic_tot_reads, somatic_pl
                )
                clone_gt_str.append(somatic_str)
                cur_nalt += gt
                cur_nonmissing += an
                tot_gq += gq
                cur_dp.append(dp)
            # Setting the info string here ...
            info_str = f"AC={cur_nalt};AF={cur_nalt / cur_nonmissing};AN={cur_nonmissing};DP={np.mean(cur_dp)};ExternalAF={external_af};SM=1"
            # Collapsing all of this into string output for this VCF record ...
            cur_var_str = (
                "\t".join(
                    [
                        cur_chrom,
                        str(cur_pos),
                        f"{cur_chrom}:{cur_pos}:{cur_ref}:{cur_alt}",
                        cur_ref,
                        cur_alt,
                        str(tot_gq / (self.J + 1.0)),
                        "PASS",
                        info_str,
                        "GT:AD:DP:GQ:PL",
                        germline_str,
                    ]
                    + clone_gt_str
                )
                + "\n"
            )
            somatic_var_strings.append(cur_var_str)
        # 2. Create strings for the somatic variants
        with open(out, "wt") as out_stream:
            out_stream.write(vcf_header)
            out_stream.write(sample_header)
            for g_str in germline_var_strings:
                out_stream.write(g_str)
            for s_str in somatic_var_strings:
                out_stream.write(s_str)
