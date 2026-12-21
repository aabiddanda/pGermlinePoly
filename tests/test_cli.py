"""End-to-end CLI integration tests for pGermlinePoly."""

import math
import re
import types

import pytest
import yaml
from click.testing import CliRunner
from cyvcf2 import VCF

from pGermlinePoly import ClonalSim
from pGermlinePoly.cli import main

runner = CliRunner()


# ---------------------------------------------------------------------------
# Session-scoped fixture: simulate a VCF once for the whole test session
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def sim_vcf_paths(tmp_path_factory):
    """Generate a realistic VCF with germline and somatic variants via ClonalSim."""
    d = tmp_path_factory.mktemp("sim_vcf")
    vcf_fp = d / "sim.vcf"

    sim = ClonalSim(seq_len=1e6, n_clones=5)
    sim.simulate_germline(seed=42)
    sim.simulate_clone_genealogy(age=80, seed=42)
    sim.sim_somatic_mutations(age=80, mut_rate=1e-7, seed=42)
    assert sim.n_somatic_mut > 0, (
        "No somatic mutations in fixture — increase mut_rate or seq_len"
    )
    sim.simulate_germline_somatic_muts()
    sim.simulate_clonal_germline_muts()
    sim.write_vcf(out=str(vcf_fp))

    cfg_fp = d / "config.yaml"
    cfg_fp.write_text(
        yaml.dump(
            {
                "ind": "IndA",
                "age": 50,
                "sex": "M",
                "clones": [f"Aclone{i}" for i in range(5)],
                "annotations": ["ExternalAF"],
            }
        )
    )

    cfg_germline_fp = d / "config_germline.yaml"
    cfg_germline_fp.write_text(
        yaml.dump(
            {
                "ind": "IndA",
                "age": 50,
                "sex": "M",
                "germline": ["Agermline"],
                "clones": [f"Aclone{i}" for i in range(5)],
                "annotations": ["ExternalAF"],
            }
        )
    )

    cfg_af_fp = d / "config_af.yaml"
    cfg_af_fp.write_text(
        yaml.dump(
            {
                "ind": "IndA",
                "age": 50,
                "sex": "M",
                "clones": [f"Aclone{i}" for i in range(5)],
                "annotations": [
                    {"field": "ExternalAF", "transform": "log10", "is_af": True}
                ],
            }
        )
    )

    return types.SimpleNamespace(
        vcf_fp=vcf_fp,
        cfg_fp=cfg_fp,
        cfg_germline_fp=cfg_germline_fp,
        cfg_af_fp=cfg_af_fp,
    )


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _run(args):
    """Invoke the CLI, converting all path-like args to strings."""
    return runner.invoke(main, [str(a) for a in args], catch_exceptions=True)


# ---------------------------------------------------------------------------
# Happy-path integration tests
# ---------------------------------------------------------------------------


def test_cli_em_default(sim_vcf_paths, tmp_path):
    """EM algorithm runs end-to-end and writes expected INFO fields when --em is passed."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "ppGermlinePoly" in content
    assert "mleVAF" in content
    assert "##lambda_ExternalAF=" in content
    assert "##kappa_hat=" in content
    assert "##pGermlinePoly=run" in content
    # minorAlleleFlipped is present by default (--reorient is on)
    assert "minorAlleleFlipped" in content
    # Optional fields must be absent when flags not passed
    assert "lrtGermlinePoly" not in content
    assert "lodMutect" not in content
    assert "rhobeta" not in content
    assert "ppGermlineGeno" not in content


def test_cli_with_germline_vcf(sim_vcf_paths, tmp_path):
    """Germline annotation path adds lambda_germline weight to VCF header."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_germline_fp,
            "--germline_vcf",
            sim_vcf_paths.vcf_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "##lambda_germline=" in content
    assert "##lambda_ExternalAF=" in content


def test_cli_lrt_flag(sim_vcf_paths, tmp_path):
    """--lrt adds lrtGermlinePoly to INFO header and data records."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--lrt",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "lrtGermlinePoly" in content
    data_lines = [line for line in content.splitlines() if not line.startswith("#")]
    assert any("lrtGermlinePoly=" in line for line in data_lines)


def test_cli_mutect2_flag(sim_vcf_paths, tmp_path):
    """--mutect2 adds lodMutect to INFO header and data records."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--mutect2",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "lodMutect" in content
    data_lines = [line for line in content.splitlines() if not line.startswith("#")]
    assert any("lodMutect=" in line for line in data_lines)


def test_cli_betabinomial_flag(sim_vcf_paths, tmp_path):
    """--betabinomial adds rhobeta to INFO header and data records."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--betabinomial",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "rhobeta" in content
    data_lines = [line for line in content.splitlines() if not line.startswith("#")]
    assert any("rhobeta=" in line for line in data_lines)


def test_cli_all_optional_flags(sim_vcf_paths, tmp_path):
    """All optional annotation flags coexist without interference."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--lrt",
            "--mutect2",
            "--betabinomial",
            "--geno",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    for field in ("lrtGermlinePoly", "lodMutect", "rhobeta", "ppGermlineGeno"):
        assert field in content, f"Expected INFO field '{field}' missing from output"


def test_cli_output_to_file(sim_vcf_paths, tmp_path):
    """Explicit -o path creates a non-empty output file."""
    out_fp = tmp_path / "explicit_out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0
    assert out_fp.exists()
    assert out_fp.stat().st_size > 0
    assert "ppGermlinePoly" in out_fp.read_text()


# ---------------------------------------------------------------------------
# Parametrized optimizer tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("algo", ["L-BFGS-B", "Powell", "Nelder-Mead"])
def test_cli_algo_parametrized(sim_vcf_paths, tmp_path, algo):
    """All three --algo choices produce valid output with ppGermlinePoly."""
    out_fp = tmp_path / f"out_{algo.replace('-', '_')}.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "--algo",
            algo,
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, f"algo={algo} failed: {result.output}"
    assert "ppGermlinePoly" in out_fp.read_text()


# ---------------------------------------------------------------------------
# Error / validation tests
# ---------------------------------------------------------------------------


def test_cli_no_analysis_flag(sim_vcf_paths, tmp_path):
    """Omitting all of --em, --lrt, --betabinomial causes a non-zero exit."""
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code != 0


def test_cli_missing_vcf(sim_vcf_paths, tmp_path):
    """Non-existent VCF path causes non-zero exit (Click Path(exists=True))."""
    result = _run(
        [
            "--vcf",
            "/nonexistent/path.vcf",
            "--config",
            sim_vcf_paths.cfg_fp,
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code != 0


def test_cli_missing_config(sim_vcf_paths, tmp_path):
    """Non-existent config path causes non-zero exit."""
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            "/nonexistent/config.yaml",
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code != 0


def test_cli_bad_config_sex(sim_vcf_paths, tmp_path):
    """Config with invalid sex value fails validate_config."""
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text(
        yaml.dump(
            {
                "ind": "IndA",
                "age": 50,
                "sex": "X",
                "clones": ["Aclone0"],
                "annotations": ["ExternalAF"],
            }
        )
    )
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            bad_cfg,
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code != 0


def test_cli_germline_config_no_germline_arg(sim_vcf_paths, tmp_path):
    """Config with germline key but no --germline_vcf arg causes non-zero exit."""
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_germline_fp,
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code != 0


def test_cli_wrong_sample(sim_vcf_paths, tmp_path):
    """Config naming a sample absent from the VCF fails check_samples."""
    bad_cfg = tmp_path / "bad_samples.yaml"
    bad_cfg.write_text(
        yaml.dump(
            {
                "ind": "IndA",
                "age": 50,
                "sex": "M",
                "clones": ["Bclone0", "Bclone1"],
                "annotations": ["ExternalAF"],
            }
        )
    )
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            bad_cfg,
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code != 0


def test_cli_missing_annotation(sim_vcf_paths, tmp_path):
    """Config requesting an annotation absent from the VCF fails check_annotations."""
    bad_cfg = tmp_path / "bad_anno.yaml"
    bad_cfg.write_text(
        yaml.dump(
            {
                "ind": "IndA",
                "age": 50,
                "sex": "M",
                "clones": [f"Aclone{i}" for i in range(5)],
                "annotations": ["NONEXISTENT_FIELD"],
            }
        )
    )
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            bad_cfg,
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code != 0


def test_cli_invalid_algo(sim_vcf_paths, tmp_path):
    """Unknown --algo value is rejected by Click's Choice validation."""
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--algo",
            "BFGS",
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code != 0


# ---------------------------------------------------------------------------
# Structural VCF output tests
# ---------------------------------------------------------------------------


def test_cli_output_vcf_parseable(sim_vcf_paths, tmp_path):
    """Output is a well-formed VCF with ppGermlinePoly and mleVAF declared in header."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0
    vcf = VCF(str(out_fp))
    assert vcf.contains("ppGermlinePoly"), "ppGermlinePoly not declared in VCF header"
    assert vcf.contains("mleVAF"), "mleVAF not declared in VCF header"


def test_cli_all_records_have_pp(sim_vcf_paths, tmp_path):
    """Every output record has a non-NaN ppGermlinePoly INFO value."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0
    records = list(VCF(str(out_fp)))
    assert len(records) > 0, "Output VCF has no records"
    for v in records:
        pp = v.INFO.get("ppGermlinePoly")
        assert pp is not None, f"Record at {v.POS} missing ppGermlinePoly"
        assert not math.isnan(float(pp)), f"ppGermlinePoly is NaN at position {v.POS}"


def test_cli_geno_flag_without_em(sim_vcf_paths, tmp_path, caplog):
    """--geno without --em exits cleanly, emits a flat-prior warning, and writes ppGermlineGeno."""
    import logging

    out_fp = tmp_path / "out.vcf"
    with caplog.at_level(logging.WARNING):
        result = _run(
            [
                "--vcf",
                sim_vcf_paths.vcf_fp,
                "--config",
                sim_vcf_paths.cfg_fp,
                "--geno",
                "-o",
                out_fp,
            ]
        )
    assert result.exit_code == 0, result.output
    assert "ppGermlineGeno" in out_fp.read_text()
    assert "flat annotation weights" in caplog.text


def test_cli_geno_flag_with_em(sim_vcf_paths, tmp_path, caplog):
    """--geno combined with --em uses EM weights; both ppGermlinePoly and ppGermlineGeno appear."""
    import logging

    out_fp = tmp_path / "out.vcf"
    with caplog.at_level(logging.WARNING):
        result = _run(
            [
                "--vcf",
                sim_vcf_paths.vcf_fp,
                "--config",
                sim_vcf_paths.cfg_fp,
                "--em",
                "--geno",
                "-o",
                out_fp,
            ]
        )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "ppGermlinePoly" in content
    assert "ppGermlineGeno" in content
    assert "flat annotation weights" not in caplog.text


def test_cli_geno_colon_format(sim_vcf_paths, tmp_path):
    """ppGermlineGeno INFO value is logP(0/0):logP(0/1):logP(1/1) — three non-positive floats."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--geno",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0
    data_lines = [
        line for line in out_fp.read_text().splitlines() if not line.startswith("#")
    ]
    assert len(data_lines) > 0
    geno_re = re.compile(r"ppGermlineGeno=([^;\s]+)")
    for line in data_lines:
        m = geno_re.search(line)
        assert m is not None, f"ppGermlineGeno missing from record: {line[:80]}"
        parts = m.group(1).split(":")
        assert len(parts) == 3, (
            f"ppGermlineGeno does not have 3 colon-separated parts: {m.group(1)}"
        )
        for p in parts:
            val = float(p)
            assert val <= 0.0, f"Log posterior must be <= 0, got {val} in {m.group(1)}"


def test_cli_mlevaf_colon_format(sim_vcf_paths, tmp_path):
    """mleVAF INFO value follows the lo:mid:hi colon-delimited format."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0
    data_lines = [
        line for line in out_fp.read_text().splitlines() if not line.startswith("#")
    ]
    assert len(data_lines) > 0
    mlevaf_re = re.compile(r"mleVAF=([^;\s]+)")
    for line in data_lines:
        m = mlevaf_re.search(line)
        assert m is not None, f"mleVAF missing from record: {line[:80]}"
        parts = m.group(1).split(":")
        assert len(parts) == 3, (
            f"mleVAF does not have 3 colon-separated parts: {m.group(1)}"
        )
        for p in parts:
            assert p, f"Empty mleVAF component in: {m.group(1)}"


# ---------------------------------------------------------------------------
# Missing annotation tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def sim_vcf_all_nan_anno_paths(tmp_path_factory, sim_vcf_paths):
    """VCF identical to sim_vcf_paths but with ExternalAF stripped from every record."""
    d = tmp_path_factory.mktemp("sim_vcf_all_nan")
    vcf_fp = d / "sim_all_nan_anno.vcf"

    raw = sim_vcf_paths.vcf_fp.read_text().splitlines(keepends=True)
    out = []
    for line in raw:
        if line.startswith("#"):
            out.append(line)
        else:
            cols = line.split("\t")
            info_parts = [
                p for p in cols[7].split(";") if not p.startswith("ExternalAF=")
            ]
            cols[7] = ";".join(info_parts) or "."
            out.append("\t".join(cols))
    vcf_fp.write_text("".join(out))
    return types.SimpleNamespace(vcf_fp=vcf_fp, cfg_fp=sim_vcf_paths.cfg_fp)


@pytest.fixture(scope="session")
def sim_vcf_missing_anno_paths(tmp_path_factory, sim_vcf_paths):
    """VCF identical to sim_vcf_paths but with ExternalAF stripped from every other record."""
    d = tmp_path_factory.mktemp("sim_vcf_missing")
    vcf_fp = d / "sim_missing_anno.vcf"

    raw = sim_vcf_paths.vcf_fp.read_text().splitlines(keepends=True)
    out = []
    data_idx = 0
    for line in raw:
        if line.startswith("#"):
            out.append(line)
        else:
            if data_idx % 2 == 1:
                cols = line.split("\t")
                info_parts = [
                    p for p in cols[7].split(";") if not p.startswith("ExternalAF=")
                ]
                cols[7] = ";".join(info_parts) or "."
                line = "\t".join(cols)
            out.append(line)
            data_idx += 1
    vcf_fp.write_text("".join(out))
    return types.SimpleNamespace(vcf_fp=vcf_fp, cfg_fp=sim_vcf_paths.cfg_fp)


def test_cli_em_missing_annotations(sim_vcf_missing_anno_paths, tmp_path):
    """--em succeeds and writes ppGermlinePoly when ~half the records lack ExternalAF."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_missing_anno_paths.vcf_fp,
            "--config",
            sim_vcf_missing_anno_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "ppGermlinePoly" in content
    assert "mleVAF" in content
    assert "##lambda_ExternalAF=" in content


def test_cli_all_flags_missing_annotations(sim_vcf_missing_anno_paths, tmp_path):
    """All analysis flags complete without error when annotation values include NaNs."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_missing_anno_paths.vcf_fp,
            "--config",
            sim_vcf_missing_anno_paths.cfg_fp,
            "--em",
            "--lrt",
            "--mutect2",
            "--betabinomial",
            "--geno",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    for field in (
        "ppGermlinePoly",
        "lrtGermlinePoly",
        "lodMutect",
        "rhobeta",
        "ppGermlineGeno",
    ):
        assert field in content, f"Expected INFO field '{field}' missing from output"


# ---------------------------------------------------------------------------
# all-NaN annotation tests
# ---------------------------------------------------------------------------


def test_cli_em_all_nan_annotation_exits_cleanly(sim_vcf_all_nan_anno_paths, tmp_path):
    """--em completes without error when an annotation is absent from every record."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_all_nan_anno_paths.vcf_fp,
            "--config",
            sim_vcf_all_nan_anno_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    assert "ppGermlinePoly" in out_fp.read_text()


def test_cli_em_all_nan_annotation_writes_degenerate_header(
    sim_vcf_all_nan_anno_paths, tmp_path
):
    """##degenerate_annotations header line names the all-NaN annotation column."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_all_nan_anno_paths.vcf_fp,
            "--config",
            sim_vcf_all_nan_anno_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "##degenerate_annotations=" in content
    assert "ExternalAF" in content


# ---------------------------------------------------------------------------
# --reorient / --no-reorient tests
# ---------------------------------------------------------------------------


def test_cli_reorient_default_adds_info_field(sim_vcf_paths, tmp_path):
    """minorAlleleFlipped appears in header and data records by default."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "minorAlleleFlipped" in content
    data_lines = [line for line in content.splitlines() if not line.startswith("#")]
    assert any("minorAlleleFlipped=" in line for line in data_lines)


def test_cli_no_reorient_omits_info_field(sim_vcf_paths, tmp_path):
    """--no-reorient suppresses the minorAlleleFlipped INFO field entirely."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "--no-reorient",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    assert "minorAlleleFlipped" not in out_fp.read_text()


def test_cli_reorient_mlevaf_always_in_range(sim_vcf_paths, tmp_path):
    """With --reorient (default), all mleVAF values must be in [0, 1] after back-conversion."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    mlevaf_re = re.compile(r"mleVAF=([^;\s]+)")
    for line in out_fp.read_text().splitlines():
        if line.startswith("#"):
            continue
        m = mlevaf_re.search(line)
        if m is None:
            continue
        for part in m.group(1).split(":"):
            val = float(part)
            assert 0.0 <= val <= 1.0, (
                f"mleVAF component {val} is outside [0,1] in: {m.group(1)}"
            )


def test_cli_anno_std(sim_vcf_paths, tmp_path):
    """--anno-std runs without error and writes ppGermlinePoly to the output VCF."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "--anno-std",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "ppGermlinePoly" in content
    assert "##lambda_intercept=" in content
    assert "##lambda_ExternalAF=" in content


def test_cli_logfile_creates_file(sim_vcf_paths, tmp_path):
    """--logfile creates the file and writes log messages to it."""
    out_fp = tmp_path / "out.vcf"
    log_fp = tmp_path / "run.log"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--lrt",
            "-o",
            out_fp,
            "--logfile",
            log_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    assert log_fp.exists()
    assert log_fp.stat().st_size > 0


def test_cli_logfile_contains_expected_messages(sim_vcf_paths, tmp_path):
    """Log file written by --logfile includes key pipeline stage messages."""
    out_fp = tmp_path / "out.vcf"
    log_fp = tmp_path / "run.log"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--lrt",
            "-o",
            out_fp,
            "--logfile",
            log_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    log_text = log_fp.read_text()
    assert "Checking config structure" in log_text
    assert "Finished VCF checks" in log_text


def test_cli_reflect_af_annotations(sim_vcf_paths, tmp_path):
    """is_af: true triggers AF reflection for reoriented sites without errors."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_af_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "ppGermlinePoly" in content
    assert "##lambda_intercept=" in content
    assert "##lambda_ExternalAF=" in content


def _het_info(out_fp):
    """Return the ppGermlinePoly values from a written VCF."""
    vals = []
    for line in out_fp.read_text().splitlines():
        if line.startswith("#"):
            continue
        for kv in line.split("\t")[7].split(";"):
            if kv.startswith("ppGermlinePoly="):
                vals.append(float(kv.split("=")[1]))
    return vals


def test_cli_het_conc_defaults_to_point_mass(sim_vcf_paths, tmp_path):
    """Without --het-conc the het component stays pinned at p = 0.5."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "##het_conc=inf" in content
    assert "##het_mode=clone" in content


def test_cli_het_conc_explicit_value_is_recorded(sim_vcf_paths, tmp_path):
    """An explicit --het-conc is applied and written to the header."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "--het-conc",
            "25",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    assert "##het_conc=25.0" in out_fp.read_text()


def test_cli_het_conc_changes_the_scores(sim_vcf_paths, tmp_path):
    """Relaxing the het component must actually move the posteriors."""
    base_fp = tmp_path / "base.vcf"
    relaxed_fp = tmp_path / "relaxed.vcf"
    args = ["--vcf", sim_vcf_paths.vcf_fp, "--config", sim_vcf_paths.cfg_fp, "--em"]
    assert _run(args + ["-o", base_fp]).exit_code == 0
    assert _run(args + ["--het-conc", "10", "-o", relaxed_fp]).exit_code == 0
    base, relaxed = _het_info(base_fp), _het_info(relaxed_fp)
    assert len(base) == len(relaxed) and len(base) > 0
    assert base != relaxed


def test_cli_het_conc_auto_runs_and_records_result(sim_vcf_paths, tmp_path):
    """--het-conc auto either calibrates or falls back, but always succeeds.

    The fixture is small enough that the calibration selections may not reach
    ``min_records``. That must degrade to the p = 0.5 point mass rather than
    raising, and the header must record whichever value was used.
    """
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "--het-conc",
            "auto",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    match = re.search(r"##het_conc=(\S+)", out_fp.read_text())
    assert match is not None
    value = float(match.group(1))
    assert math.isinf(value) or 0.0 < value < 1e12


def test_cli_het_conc_auto_rejects_site_mode(sim_vcf_paths, tmp_path):
    """Calibrating a site-level concentration would be circular, so it errors."""
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "--het-conc",
            "auto",
            "--het-mode",
            "site",
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code != 0
    assert "circular" in result.output


@pytest.mark.parametrize("bad", ["banana", "-5", "0"])
def test_cli_het_conc_rejects_invalid_values(sim_vcf_paths, tmp_path, bad):
    """Non-numeric and non-positive concentrations are rejected."""
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "--het-conc",
            bad,
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code != 0
    assert "--het-conc" in result.output


def test_cli_het_mode_site_accepted_with_explicit_conc(sim_vcf_paths, tmp_path):
    """Site mode runs when the concentration is supplied explicitly."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "--het-conc",
            "400",
            "--het-mode",
            "site",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    content = out_fp.read_text()
    assert "##het_conc=400.0" in content
    assert "##het_mode=site" in content


def test_cli_writes_version_header(sim_vcf_paths, tmp_path):
    """The output records the code version that produced it.

    The EM M-step objective changed in 0.0.7, so outputs are not comparable
    across that boundary; the header is what makes an old file identifiable.
    """
    from pGermlinePoly import __version__

    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    assert f"##pGermlinePoly_version={__version__}" in out_fp.read_text()


@pytest.mark.parametrize(
    "flag", ["--em", "--lrt", "--mutect2", "--betabinomial", "--geno"]
)
def test_cli_version_header_present_for_every_mode(sim_vcf_paths, tmp_path, flag):
    """The version header is written regardless of which analysis was run."""
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            flag,
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    assert "##pGermlinePoly_version=" in out_fp.read_text()


# ---------------------------------------------------------------------------
# --nthreads caps every thread pool
# ---------------------------------------------------------------------------


def test_cli_nthreads_caps_and_restores_thread_pools(
    sim_vcf_paths, tmp_path, monkeypatch
):
    """-t sets the OpenMP and BLAS limits for the run and restores them after."""
    import poly_utils
    from pGermlinePoly import cli as cli_mod

    seen = {}

    def spy_set_num_threads(n):
        seen.setdefault("omp", []).append(n)
        return poly_utils.set_num_threads(n)

    real_limits = cli_mod.threadpool_limits

    def spy_threadpool_limits(*args, **kwargs):
        seen["blas"] = (args, kwargs)
        return real_limits(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "set_num_threads", spy_set_num_threads)
    monkeypatch.setattr(cli_mod, "threadpool_limits", spy_threadpool_limits)
    before = poly_utils.max_threads()
    out_fp = tmp_path / "out.vcf"
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-t",
            "2",
            "-o",
            out_fp,
        ]
    )
    assert result.exit_code == 0, result.output
    # Set to 2 at the start, then restored to the previous value on close.
    assert seen["omp"] == [2, before]
    assert seen["blas"][1] == {"limits": 2, "user_api": "blas"}
    assert poly_utils.max_threads() == before


def test_cli_nthreads_rejects_zero(sim_vcf_paths, tmp_path):
    result = _run(
        [
            "--vcf",
            sim_vcf_paths.vcf_fp,
            "--config",
            sim_vcf_paths.cfg_fp,
            "--em",
            "-t",
            "0",
            "-o",
            tmp_path / "out.vcf",
        ]
    )
    assert result.exit_code == 2
    assert "--nthreads" in result.output
