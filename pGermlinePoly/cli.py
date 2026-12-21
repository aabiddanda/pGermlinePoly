"""CLI for pGermlinePoly Estimation in VCF."""

import logging

import rich_click as click
import numpy as np
from tqdm import tqdm
from cyvcf2 import VCF, Writer
from threadpoolctl import threadpool_limits
import sys

from poly_utils import set_num_threads

from pGermlinePoly import (
    ProbGermline,
    MutectLOD,
    BetaOverdispersion,
    __version__,
)
from pGermlinePoly.io import (
    validate_config,
    check_samples,
    check_annotations,
    create_germline_anno,
    create_anno,
    create_read_matrix,
    indexed_record_count,
    parse_annotation,
    is_af_annotation,
    annotation_transform_name,
)


def limit_threads(nthreads):
    """Cap every thread pool of this process at ``nthreads`` for one command.

    Sets the OpenMP thread count of the ``poly_utils`` kernels and limits
    the BLAS pools NumPy and SciPy use. cyvcf2 receives ``nthreads``
    separately when each VCF is opened. Both limits are restored when the
    click command finishes, so in-process callers (e.g. tests using
    ``CliRunner``) are left as they were.

    Parameters
    ----------
    nthreads : int
        Maximum number of threads, at least 1.
    """
    previous = set_num_threads(nthreads)
    blas_limiter = threadpool_limits(limits=nthreads, user_api="blas")
    ctx = click.get_current_context(silent=True)
    if ctx is not None:
        ctx.call_on_close(lambda: set_num_threads(previous))
        ctx.call_on_close(blas_limiter.restore_original_limits)
    logging.info("Using at most %d thread(s).", nthreads)


def setup_logging(logfile=None):
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if logfile:
        handler = logging.FileHandler(logfile)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
            )
        )
        root.addHandler(handler)
    elif not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
            )
        )
        root.addHandler(handler)


@click.command(
    help=(
        "Inference of annotation-informed probability of germline polymorphism "
        "from somatic clonal sequencing data using an EM algorithm that jointly "
        "estimates logistic annotation weights (lambda) and a Beta-Binomial error "
        "concentration (kappa)."
    ),
    context_settings=dict(show_default=True),
)
@click.option(
    "--vcf",
    "-v",
    required=True,
    type=click.Path(exists=True),
    help="Input VCF file for all clones.",
)
@click.option(
    "--germline_vcf",
    "-g",
    required=False,
    type=click.Path(exists=True),
    help="Input VCF for germline sample.",
)
@click.option(
    "--config",
    "-c",
    required=True,
    type=click.Path(exists=True),
    help="Input config file detailing clonal structure.",
)
@click.option(
    "--nthreads",
    "-t",
    required=False,
    type=click.IntRange(min=1),
    default=1,
    help=(
        "Number of threads. Caps every thread pool the run uses: the OpenMP "
        "likelihood kernels, NumPy/SciPy's BLAS, and htslib VCF decoding."
    ),
)
@click.option(
    "--algo",
    "-a",
    required=False,
    default="L-BFGS-B",
    type=click.Choice(["L-BFGS-B", "Powell", "Nelder-Mead"], case_sensitive=True),
    help="Optimization algorithm for the EM M-step.",
)
@click.option(
    "--eps",
    "-e",
    required=False,
    default=1e-3,
    type=float,
    help="Error rate for read-level alleles.",
)
@click.option(
    "--delta",
    "-d",
    required=False,
    default=1e-4,
    type=float,
    help="EM convergence threshold (absolute change in log-likelihood).",
)
@click.option(
    "--max-iter",
    required=False,
    default=50,
    type=int,
    help="Maximum number of EM iterations before stopping regardless of convergence.",
)
@click.option(
    "--em",
    required=False,
    default=False,
    is_flag=True,
    type=bool,
    help="Run the EM algorithm to estimate annotation weights (lambda) and Beta-Binomial concentration (kappa).",
)
@click.option(
    "--lrt",
    required=False,
    default=False,
    is_flag=True,
    type=bool,
    help="Frequentist likelihood ratio test testing deviation from germline heterozygote.",
)
@click.option(
    "--mutect2",
    required=False,
    default=False,
    is_flag=True,
    type=bool,
    help="LOD Score from Mutect2.",
)
@click.option(
    "--betabinomial",
    required=False,
    default=False,
    is_flag=True,
    type=bool,
    help="Implement the Beta-Binomial overdispersion method from Spencer-Chapman et al.",
)
@click.option(
    "--geno",
    required=False,
    default=False,
    is_flag=True,
    type=bool,
    help=(
        "Compute per-site log-posterior probabilities over germline genotypes "
        "{0/0, 0/1, 1/1} at the clonal phylogeny root. Uses annotation weights "
        "estimated by --em when available; otherwise applies flat (zero) weights "
        "and issues a warning."
    ),
)
@click.option(
    "--out",
    "-o",
    required=True,
    type=str,
    default="-",
    help="Output VCF file (defaults to stdout)",
)
@click.option(
    "--reorient/--no-reorient",
    required=False,
    default=True,
    help=(
        "Re-orient sites where the pooled alt frequency exceeds 0.5 so that "
        "the alt column always tracks the minority allele during modeling. "
        "mleVAF is always reported relative to the original ALT allele. "
        "Disable with --no-reorient to reproduce pre-v0.0.5 behaviour."
    ),
)
@click.option(
    "--anno-std",
    required=False,
    default=False,
    is_flag=True,
    type=bool,
    help=(
        "Standardize each annotation column (post-transform) to zero mean and "
        "unit variance before fitting. Improves optimizer convergence when "
        "annotations are on very different scales. The intercept column is "
        "never standardized."
    ),
)
@click.option(
    "--het-conc",
    required=False,
    default="none",
    type=str,
    help=(
        "Concentration of the symmetric Beta(c/2, c/2) prior on the germline "
        "heterozygote VAF, which lets the het component absorb allelic "
        "imbalance instead of being pinned at exactly 0.5. "
        "'none' (default) keeps the p=0.5 point mass and reproduces earlier "
        "releases; 'auto' estimates it from the data with "
        "ProbGermline.calibrate_het_conc; a float sets it directly. "
        "Smaller values are more permissive: c is roughly 2x the mean "
        "per-clone depth, and the implied read-count variance inflation over "
        "binomial is 1 + (n-1)/(c+1)."
    ),
)
@click.option(
    "--het-mode",
    required=False,
    default="clone",
    type=click.Choice(["clone", "site"]),
    help=(
        "Whether the heterozygote VAF is drawn once per clone or once per "
        "site (shared across clones, i.e. pooled counts). Only 'clone' may be "
        "combined with '--het-conc auto': calibration selects on the pooled "
        "allele fraction, which is the very quantity a site-level "
        "concentration describes, so estimating it that way is circular."
    ),
)
@click.option(
    "--logfile",
    required=False,
    default=None,
    type=click.Path(dir_okay=False, writable=True),
    help="Write log messages to this file instead of stderr.",
)
def main(
    vcf,
    germline_vcf,
    config,
    nthreads,
    algo,
    eps,
    delta,
    max_iter,
    em,
    lrt,
    mutect2,
    betabinomial,
    geno,
    out,
    reorient,
    anno_std,
    het_conc,
    het_mode,
    logfile,
):
    """Run the pGermlinePoly inference pipeline on an input VCF.

    Validates the config and VCF, extracts read counts and annotations,
    runs the EM algorithm to estimate logistic annotation weights (lambda)
    and the Beta-Binomial concentration (kappa), then writes an annotated
    output VCF with per-site ``ppGermlinePoly`` and ``mleVAF`` INFO fields.
    Optional flags add ``lrtGermlinePoly``, ``lodMutect``, and ``rhobeta``.
    """
    setup_logging(logfile)
    limit_threads(nthreads)
    if not any([em, lrt, mutect2, betabinomial, geno]):
        raise click.UsageError(
            "At least one of --em, --lrt, --mutect2, or --betabinomial must be specified."
        )
    het_conc_arg = str(het_conc).strip().lower()
    if het_conc_arg in ("none", "inf", "off"):
        het_conc_value = np.inf
    elif het_conc_arg == "auto":
        het_conc_value = "auto"
    else:
        try:
            het_conc_value = float(het_conc_arg)
        except ValueError:
            raise click.UsageError(
                f"--het-conc must be 'none', 'auto', or a positive float; "
                f"got {het_conc!r}."
            )
        if het_conc_value <= 0.0:
            raise click.UsageError(
                f"--het-conc must be positive; got {het_conc_value}."
            )
    if het_conc_value == "auto" and het_mode != "clone":
        raise click.UsageError(
            "--het-conc auto requires --het-mode clone. Calibration selects "
            "sites on their pooled allele fraction, which is what a "
            "site-level concentration measures, so the estimate would be "
            "circular. Pass an explicit --het-conc for --het-mode site."
        )
    if het_conc_value != "auto" and not np.isinf(het_conc_value) and not em:
        logging.warning(
            "--het-conc only affects the EM model; it is ignored without --em."
        )
    logging.info("Checking config structure ...")
    config = validate_config(config)
    logging.info("Finished config structure check!")
    logging.info(f"Starting VCF checks on {vcf}...")
    samples = config["clones"]
    annotations = config["annotations"]
    cur_vcf = VCF(vcf, samples=samples)
    check_samples(cur_vcf, samples=samples)
    check_annotations(cur_vcf, annotations=annotations)
    logging.info(f"Finished VCF checks on {vcf}!")
    logging.info(f"Extracting read data from {vcf} for inference...")
    clonal_vcf = VCF(vcf, samples=config["clones"], threads=nthreads)
    clone_reads = create_read_matrix(
        clonal_vcf, n_records=indexed_record_count(vcf, clonal_vcf)
    )
    logging.info(
        f"Extracted read data from {vcf} across {len(config['clones'])} clones!"
    )
    logging.info(f"Extracting annotation data for inference from {vcf}...")
    anno_vcf = VCF(vcf, samples=config["clones"], threads=nthreads)
    anno = create_anno(anno_vcf, annotations=annotations)
    logging.info(f"Extracted annotation data from {vcf} across {len(annotations)}")
    if "germline" in config:
        assert germline_vcf is not None
        # NOTE: this could be provided as an alternative VCF as well ...
        logging.info(
            f"Extracting germline annotation from {germline_vcf} for inference..."
        )
        germ_vcf_check = VCF(germline_vcf, samples=config["germline"])
        check_samples(germ_vcf_check, samples=config["germline"])
        germ_vcf = VCF(germline_vcf, samples=config["germline"], threads=nthreads)
        germline_anno = create_germline_anno(germ_vcf)
        logging.info(f"Extracted germline annotation from {vcf} for inference!")
        full_anno = np.hstack([germline_anno[:, None], anno])
    else:
        full_anno = anno

    # Prepend intercept so the logit prior has a learnable baseline.
    # Without it, sites with annotation = 0 are locked at logit = 0 (prior = 0.5).
    full_anno = np.hstack([np.ones((full_anno.shape[0], 1)), full_anno])
    p_germline = ProbGermline(
        X=clone_reads,
        Theta=full_anno,
        mu=eps,
        het_conc=np.inf if het_conc_value == "auto" else het_conc_value,
        het_mode=het_mode,
    )

    # Reorientation and AF reflection happen before imputation so that NaN
    # sites (absent from the population reference) are not reflected.
    # Column offset: 1 for intercept, +1 more if a germline annotation is present.
    config_anno_col_offset = 2 if "germline" in config else 1
    af_col_indices = []
    af_transform_names = []
    for i, a in enumerate(annotations):
        if is_af_annotation(a):
            af_col_indices.append(config_anno_col_offset + i)
            af_transform_names.append(annotation_transform_name(a))

    if reorient:
        logging.info("Re-orienting sites to the minor allele...")
        p_germline.reorient_to_minor_allele()
        logging.info(
            f"Flipped {p_germline.flipped.sum()} / {p_germline.M} sites to "
            "minor-allele orientation."
        )
        if af_col_indices:
            logging.info(
                f"Reflecting {len(af_col_indices)} AF annotation column(s) for "
                "reoriented sites..."
            )
            p_germline.reflect_af_annotations(af_col_indices, af_transform_names)
            logging.info("Finished reflecting AF annotation columns!")

    # For AF annotations, impute missing sites (absent from the population
    # reference) with a floor value well below the rarest observed entry rather
    # than the column mean.  Sites not in gnomAD are rare/novel and should
    # receive a low-AF prior, not the average AF of sites that are present.
    af_col_fill_values = {}
    for col, tname in zip(af_col_indices, af_transform_names):
        col_vals = p_germline.Theta[:, col]
        if tname == "log10":
            # Two log10-units below the rarest in-DB site (e.g. -7 if min is -5)
            floor = float(np.nanmin(col_vals)) - 2.0
        else:
            # Raw or sqrt-transformed AF: absent = 0 frequency
            floor = 0.0
        af_col_fill_values[col] = floor
        logging.info(
            "AF annotation column %d (transform=%s): imputing %d missing sites "
            "with floor value %.4f instead of column mean.",
            col,
            tname,
            int(np.isnan(col_vals).sum()),
            floor,
        )

    logging.info("Imputing missing annotations...")
    p_germline.impute_anno(
        col_fill_values=af_col_fill_values if af_col_fill_values else None
    )
    logging.info("Finished imputing missing annotations!")
    if anno_std:
        logging.info("Standardizing annotation columns (post-imputation)...")
        # Skip column 0 (intercept); standardize annotation columns in-place.
        for col in range(1, p_germline.Theta.shape[1]):
            mu_col = np.nanmean(p_germline.Theta[:, col])
            sd_col = np.nanstd(p_germline.Theta[:, col])
            if sd_col > 1e-10:
                p_germline.Theta[:, col] = (p_germline.Theta[:, col] - mu_col) / sd_col
            else:
                logging.warning(
                    f"Annotation column {col} has near-zero variance (sd={sd_col:.2e}); "
                    "skipping standardization for this column."
                )
        logging.info("Finished standardizing annotation columns!")
    if em:
        logging.info("Estimating Naive VAF from pooled reads...")
        p_germline.mle_vaf()
        logging.info("Finished VAF estimation from pooled reads!")
        if het_conc_value == "auto":
            logging.info("Calibrating heterozygote VAF concentration...")
            c_hat = p_germline.calibrate_het_conc(method="both")
            if np.isnan(c_hat):
                logging.warning(
                    "Calibration failed to produce an estimate; falling back "
                    "to the p=0.5 point-mass heterozygote component."
                )
            else:
                p_germline.het_conc = c_hat
                logging.info("Calibrated het_conc = %.4f (mode=%s)", c_hat, het_mode)
        logging.info("Starting EM-algorithm...")
        _, lambdas_hat, betas_hat, kappa_hat = p_germline.em_algo(
            algo=algo, delta_logll=delta, max_iter=max_iter
        )
        logging.info("Finished EM-algorithm!")
        logging.info("Estimating MLE VAF ...")
        ci_mle_p = p_germline.est_vaf_CI()
        logging.info("Finished estimating MLE VAF!")
        logging.info("Estimating posterior probability of germline heterozygosity...")
        pp_germline_poly = p_germline.post_prob_poly(
            lambdas=lambdas_hat, betas=betas_hat, kappa=kappa_hat
        )
    if geno:
        if em:
            logging.info("Estimating germline genotype posteriors using EM weights...")
            log_post_geno = p_germline.est_germline_genotype(
                lambdas=lambdas_hat, betas=betas_hat
            )
        else:
            logging.warning(
                "--geno was requested without --em; germline genotype posteriors "
                "will use flat annotation weights (lambdas=0). Run with --em for "
                "annotation-informed priors."
            )
            log_post_geno = p_germline.est_germline_genotype()
        logging.info("Finished estimating germline genotype posteriors!")
    if lrt:
        logging.info("Estimating the naive likelihood ratio ...")
        loglik_ratio = p_germline.loglik_ratio_het(eps=eps)
        logging.info("Finished estimation of VAF and likelihood ratio!")
    if mutect2:
        logging.info("Estimating LOD Score under the Mutect2 Model ...")
        mutect_lod = MutectLOD(X=clone_reads)
        mutect_lod.lod_scores()
        mutect_lod.lod_germline()
        logging.info("Estimated LOD under Mutect2 model!")
    if betabinomial:
        logging.info("Estimating rho for Beta-Binomial overdispersion ...")
        beta_disp = BetaOverdispersion(X=clone_reads)
        if reorient:
            beta_disp.reorient_to_minor_allele()
        rhos = beta_disp.estimate_rhos()
        logging.info("Estimated rho for Beta-Binomial overdispersion!")
    logging.info(f"Writing annotated VCF output to {out} ...")
    out_vcf = VCF(vcf, samples=samples, threads=nthreads)
    if reorient:
        out_vcf.add_info_to_header(
            {
                "ID": "minorAlleleFlipped",
                "Number": 1,
                "Type": "Integer",
                "Description": (
                    "1 if alt/ref reads were swapped before modeling so the alt "
                    "column tracks the minor allele. mleVAF is always reported "
                    "relative to the original ALT allele."
                ),
            }
        )
    if em:
        out_vcf.add_info_to_header(
            {
                "ID": "ppGermlinePoly",
                "Number": 1,
                "Type": "Float",
                "Description": "Log posterior probability of germline polymorphism.",
            }
        )
        out_vcf.add_info_to_header(
            {
                "ID": "mleVAF",
                "Number": 1,
                "Type": "String",
                "Description": (
                    "MLE estimate of variant allele frequency and 95% CI "
                    "(lo:mle:hi), always relative to the original ALT allele."
                ),
            }
        )
    if lrt:
        out_vcf.add_info_to_header(
            {
                "ID": "lrtGermlinePoly",
                "Number": 1,
                "Type": "Float",
                "Description": "likelihood ratio estimate of difference from germline heterozygote.",
            }
        )
    if mutect2:
        out_vcf.add_info_to_header(
            {
                "ID": "lodMutect",
                "Number": 1,
                "Type": "Float",
                "Description": "LOD Score from Mutect.",
            }
        )
    if betabinomial:
        out_vcf.add_info_to_header(
            {
                "ID": "rhobeta",
                "Number": 1,
                "Type": "Float",
                "Description": "Beta-Binomial overdispersion from Spencer-Chapman et al.",
            }
        )
    if geno:
        out_vcf.add_info_to_header(
            {
                "ID": "ppGermlineGeno",
                "Number": 1,
                "Type": "String",
                "Description": (
                    "Log posterior probabilities of germline genotypes at the "
                    "clonal phylogeny root, formatted as logP(0/0):logP(0/1):logP(1/1)."
                ),
            }
        )
    if em:
        raw_anno_names = [parse_annotation(a)[0] for a in config["annotations"]]
        if "germline" in config:
            anno_names = ["intercept", "germline"] + raw_anno_names
        else:
            anno_names = ["intercept"] + raw_anno_names
        for a, lhat in zip(anno_names, lambdas_hat):
            out_vcf.add_to_header(f"##lambda_{a}={lhat}")
        out_vcf.add_to_header(f"##kappa_hat={kappa_hat}")
        out_vcf.add_to_header(f"##het_conc={p_germline.het_conc}")
        out_vcf.add_to_header(f"##het_mode={p_germline.het_mode}")
        all_nan_cols = getattr(p_germline, "all_nan_cols", set())
        if all_nan_cols:
            degenerate_names = [
                anno_names[c] for c in sorted(all_nan_cols) if c < len(anno_names)
            ]
            out_vcf.add_to_header(
                f"##degenerate_annotations={','.join(degenerate_names)}"
            )
    # Recorded so an output can be traced to the code that produced it: the
    # EM M-step objective changed in 0.0.7, so lambda, kappa, and every
    # ppGermlinePoly value differ from earlier releases for the same input.
    out_vcf.add_to_header(f"##pGermlinePoly_version={__version__}")
    out_vcf.add_to_header(f"##pGermlinePoly=run {' '.join(sys.argv[1:])}")
    write_vcf = Writer(fname=out, tmpl=out_vcf)
    write_vcf.write_header()
    i = 0
    for v in tqdm(out_vcf):
        if reorient:
            v.INFO["minorAlleleFlipped"] = int(p_germline.flipped[i])
        if em:
            v.INFO["ppGermlinePoly"] = pp_germline_poly[i]
            lo, mle, hi = ci_mle_p[i, 0], ci_mle_p[i, 1], ci_mle_p[i, 2]
            if reorient and p_germline.flipped[i]:
                # Minor-allele CI → original ALT allele: invert and swap bounds
                v.INFO["mleVAF"] = f"{1 - hi}:{1 - mle}:{1 - lo}"
            else:
                v.INFO["mleVAF"] = f"{lo}:{mle}:{hi}"
        if lrt:
            v.INFO["lrtGermlinePoly"] = loglik_ratio[i]
        if mutect2:
            v.INFO["lodMutect"] = mutect_lod.lod_germline[i]
        if betabinomial:
            v.INFO["rhobeta"] = rhos[i]
        if geno:
            v.INFO["ppGermlineGeno"] = (
                f"{log_post_geno[i, 0]}:{log_post_geno[i, 1]}:{log_post_geno[i, 2]}"
            )
        write_vcf.write_record(v)
        i += 1
    write_vcf.close()
    logging.info(f"Wrote annotated VCF output to {out}!")
