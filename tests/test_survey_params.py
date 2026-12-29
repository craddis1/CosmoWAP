"""Tests for cosmo_wap.survey_params — init, attributes, update, BF_split, other surveys."""

import numpy as np
import pytest

import cosmo_wap as cw
from cosmo_wap.survey_params import SurveyParams

# ── Euclid survey basics ─────────────────────────────────────────────────────


class TestEuclidInit:
    def test_z_range_is_two_element(self, survey_params):
        assert len(survey_params.z_range) == 2
        assert survey_params.z_range[0] < survey_params.z_range[1]

    def test_fsky_in_unit_interval(self, survey_params):
        assert 0 < survey_params.f_sky <= 1

    def test_bias_and_number_density_positive(self, survey_params):
        z = np.linspace(*survey_params.z_range, 20)
        assert np.all(survey_params.b_1(z) > 0)
        assert np.all(survey_params.n_g(z) > 0)


# ── update() ─────────────────────────────────────────────────────────────────


class TestSurveyUpdate:
    def test_update_changes_copy_without_mutating_original(self, survey_params):
        original_fsky = survey_params.f_sky
        updated = survey_params.update(f_sky=0.123)
        assert updated is not survey_params
        assert updated.f_sky == pytest.approx(0.123)
        assert survey_params.f_sky == pytest.approx(original_fsky)


# ── BF_split ─────────────────────────────────────────────────────────────────


class TestBFSplit:
    @pytest.fixture(scope="class")
    @classmethod
    def split_tracers(cls, survey_params):
        """Split Euclid at a flux cut brighter than the main cut."""
        return survey_params.BF_split(5e-16)

    def test_density_sum(self, survey_params, split_tracers):
        """Two tracers, both populated, n_bright + n_faint ≈ n_total at the survey redshifts."""
        bright, faint = split_tracers
        z = np.linspace(*survey_params.z_range, 30)
        assert np.all(bright.n_g(z) > 0) and np.all(faint.n_g(z) > 0)
        n_total = survey_params.n_g(z)
        n_sum = bright.n_g(z) + faint.n_g(z)
        np.testing.assert_allclose(n_sum, n_total, rtol=0.02)


# ── Other surveys ────────────────────────────────────────────────────────────


class TestOtherSurveys:
    @pytest.fixture(scope="class", params=["SKAO1", "SKAO2", "DM_part"])
    @classmethod
    def survey(cls, request, cosmo):
        cls = getattr(SurveyParams, request.param)
        return cls(cosmo)

    def test_fsky_bias_and_ng_valid(self, survey):
        z = np.mean(survey.z_range)
        assert 0 < survey.f_sky <= 1
        assert survey.b_1(z) > 0
        assert survey.n_g(z) > 0


# ── SPHEREx ──────────────────────────────────────────────────────────────────


class TestSPHEREx:
    @pytest.fixture(scope="class")
    @classmethod
    def spherex(cls, cosmo):
        return SurveyParams.SPHEREx(cosmo)

    @pytest.fixture(scope="class")
    @classmethod
    def samples(cls, cosmo, spherex):
        return [spherex] + [SurveyParams.SPHEREx(cosmo, sample=i) for i in range(1, 5)]

    @pytest.fixture(scope="class")
    @classmethod
    def data(cls, spherex):
        """The vendored table the survey is built from - bin centres, n_g and b_g."""
        zz = np.mean(spherex.SPHERExData[:, :2], axis=1)
        return zz, spherex.SPHERExData[:, 2:7], spherex.SPHERExData[:, 7:]

    def test_fsky_is_dore_masked_sky(self, spherex):
        """75% of sky after galactic masking - Dore et al. Sec. VI H, not full sky."""
        assert spherex.f_sky == pytest.approx(0.75)

    def test_all_samples_build(self, samples):
        for sp in samples:
            z = np.linspace(*sp.z_range, 20)
            assert np.all(sp.n_g(z) > 0)
            assert np.all(sp.b_1(z) > 0)

    def test_number_density_interpolates_table(self, samples, data):
        """n_g reproduces the tabulated densities at the bin centres it splines through."""
        zz, n_g, _ = data
        for sample, sp in enumerate(samples):
            np.testing.assert_allclose(sp.n_g(zz), n_g[:, sample], rtol=1e-8)

    def test_bias_fit_tracks_table(self, samples, data):
        """The b_1 fit follows the tabulated biases - loose, they carry catalogue scatter."""
        zz, _, b_g = data
        for sample, sp in enumerate(samples):
            assert np.sqrt(np.mean((sp.b_1(zz) - b_g[:, sample]) ** 2)) < 0.6

    def test_z_range_within_table(self, spherex, data):
        """Bin centres, so the log-spline of n_g is never extrapolated."""
        zz, _, _ = data
        assert spherex.z_range[0] == pytest.approx(zz[0])
        assert spherex.z_range[1] == pytest.approx(zz[-1])

    def test_biases_from_luminosity_function(self, spherex):
        """Q and b_e come from the WISE LF, so they are smooth where the table is not."""
        assert spherex.LF is not None
        z = np.linspace(*spherex.z_range, 30)
        assert np.all(np.isfinite(spherex.Q(z)))
        assert np.all(np.isfinite(spherex.be(z)))
        assert np.all(np.diff(spherex.Q(z)) > 0)

    def test_bias_not_overwritten_by_lf(self, spherex, data):
        """compute_luminosity must not substitute the parent H-alpha b_1 model."""
        zz, _, b_g = data
        A, beta, gamma = spherex.b_1_fits[0]
        np.testing.assert_allclose(spherex.b_1(zz), A * (1 + beta * zz) ** gamma)


@pytest.mark.parametrize("name, split", [("Euclid", 6e-16), ("BGS", 19.5)])
def test_split_leaves_the_total_survey(cosmo, name, split):
    survey = getattr(SurveyParams, name)(cosmo)
    tracers = survey.BF_split(split)
    assert not hasattr(survey, "split")
    assert not cw.ClassWAP(cosmo, survey, verbose=False).multi_tracer
    assert cw.ClassWAP(cosmo, tracers, verbose=False).multi_tracer


def test_lone_bright_sample_is_one_tracer(cosmo):
    bright, _ = SurveyParams.Euclid(cosmo).BF_split(6e-16)
    cf = cw.ClassWAP(cosmo, bright, verbose=False)
    assert not cf.multi_tracer and cf.n_g(1.2) == pytest.approx(bright.n_g(1.2))


def test_spherex_split_explains_itself(cosmo):
    with pytest.raises(ValueError, match="subsamples"):
        SurveyParams.SPHEREx(cosmo).BF_split(fraction=0.5)
