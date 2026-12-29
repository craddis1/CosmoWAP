"""Tests for cosmo_wap.lib.lf_priors - the (n_evol, Q) components of LFBiasPrior and SelectionPrior, and the
GPBiasPrior that couples redshift bins.

Fisher and sampler use the small session fixtures (2 bins, kmax=0.1); the split is the fixed-cut
Euclid BF_split of conftest.forecast_mt, plus a fixed-fraction one here.
"""

import numpy as np
import pytest

import cosmo_wap as cw
from cosmo_wap.lib.lf_priors import (
    ConstantBiasPrior,
    GPBiasPrior,
    LFBiasPrior,
    SelectionPrior,
    count_slope,
    joint_covariance,
)

TERMS = dict(kernels=[], terms=["NPP", "GR2", "Loc"], pkln=[0, 2], fNL=5.0, verbose=False)


def tracers(cf):
    return {["X", "Y"][s.t]: s for s in set(cf.survey)}


@pytest.fixture(scope="module")
def cf_fraction(cosmo):
    return cw.ClassWAP(cosmo, cw.SurveyParams.Euclid(cosmo).BF_split(fraction=0.3), verbose=False)


def test_count_slope_two_redshifts(cosmo):
    zz = np.array([1.0, 1.5])
    n_g = (1 + zz) ** 3 * cosmo.Hubble(zz) / cosmo.comoving_distance(zz) ** 2
    np.testing.assert_allclose(count_slope(cosmo, n_g, zz), 3.0, atol=1e-12)


# ── LFBiasPrior: components at the fiducial luminosity function ──────────────


class TestLFComponents:
    """At the fiducial LF parameters every component is the survey's own selection function - n_evol from
    count_slope(n_g) agrees with the n_evol a tracer inverts from its b_e (SetSurveyFunctions.set_selection)."""

    def check(self, prior, LF, cf):
        fid = prior.evaluate(LF)
        tr = tracers(cf)
        for i, name in enumerate(prior.components):
            base, label = (name[1:], name[0]) if name[0] in "XY" else (name, "X")
            ref = getattr(tr[label], base)(prior.z_grid)
            # np.gradient end points differ from the tracer's spline - compare the interior
            np.testing.assert_allclose(fid[i][2:-2], ref[2:-2], atol=1e-3, err_msg=name)

    def test_single(self, survey_params, cosmo_funcs):
        prior = LFBiasPrior.from_survey(survey_params, n_samples=20, seed=0)
        assert prior.components == ["n_evol", "be", "Q"]
        self.check(prior, survey_params.LF, cosmo_funcs)

    def test_split(self, forecast_mt):
        cf = forecast_mt.cosmo_funcs
        prior = LFBiasPrior.from_survey(cf.survey_params, n_samples=20, seed=0)
        assert prior.components == ["Xn_evol", "Xbe", "XQ", "Yn_evol", "Ybe", "YQ"]
        self.check(prior, cf.survey_params[0].LF, cf)

    def test_fraction_split(self, cf_fraction):
        """The bright cut re-solved per draw - at the fiducial it is the survey's own, n_evol shared."""
        prior = LFBiasPrior.from_survey(cf_fraction.survey_params, n_samples=20, seed=0)
        assert prior.components == ["n_evol", "Xbe", "XQ", "Ybe", "YQ"]
        self.check(prior, cf_fraction.survey_params[0].LF, cf_fraction)  # 'n_evol' against the bright
        n_evol, faint = prior.evaluate(prior.LF)[0], tracers(cf_fraction)["Y"]
        np.testing.assert_allclose(n_evol[2:-2], faint.n_evol(prior.z_grid)[2:-2], atol=1e-3)


class TestLFFisher:
    @pytest.fixture(scope="class")
    @classmethod
    def prior(cls, survey_params):
        return LFBiasPrior.from_survey(survey_params, n_samples=50, seed=0)

    @pytest.mark.parametrize("basis", [["n_evol", "Q"], ["be", "Q"]])
    def test_prior_tightens(self, forecast, prior, basis):
        """Either selection basis finds its components in the prior."""
        try:
            free = forecast.get_fish(["fNL"], per_bin_params=basis, **TERMS).errors[0]
            prior_err = forecast.get_fish(["fNL"], per_bin_params=basis, bias_prior=prior, **TERMS).errors[0]
        finally:
            forecast.set_selection_basis([])  # session fixture - leave it in the (n_evol, Q) basis
        assert prior_err < free


class TestLFJoint:
    """A draw moves the whole curve, so the push-forward correlates the bins - joint_covariance keeps that."""

    def test_single_component_single_bin(self, forecast, survey_params):
        prior = LFBiasPrior.from_survey(survey_params, n_samples=50, seed=0)
        z = forecast.z_mid[:1]
        joint = prior.joint_covariance(z, ["Q"])
        assert joint.shape == (1, 1)
        np.testing.assert_allclose(joint, (1 + prior.nugget) * prior.covariance(z, ["Q"])[0])
        cum = forecast.get_cumulative_fish(["fNL"], per_bin_params=["Q"], bias_prior=prior, **TERMS)
        single = GPBiasPrior({"Q": np.sqrt(joint.item())}, length=0)
        ref = forecast.get_cumulative_fish(["fNL"], per_bin_params=["Q"], bias_prior=single, **TERMS)
        np.testing.assert_allclose(cum[0].fisher_matrix, ref[0].fisher_matrix)

    def test_blocks_and_correlation(self, survey_params):
        prior = LFBiasPrior.from_survey(survey_params, n_samples=200, seed=0, nugget=0)
        zz = np.array([1.0, 1.4])
        joint, per_z = prior.joint_covariance(zz, ["be", "Q"]), prior.covariance(zz, ["be", "Q"])
        assert joint.shape == (4, 4)
        for k in range(2):
            block = slice(2 * k, 2 * k + 2)
            np.testing.assert_allclose(joint[block, block], per_z[k], rtol=1e-10)
        assert joint[1, 3] / np.sqrt(joint[1, 1] * joint[3, 3]) > 0.8  # Q at z=1 and z=1.4

    def test_nugget(self, survey_params):
        """A fraction of each entry's own variance, on the diagonal only."""
        zz, names = np.array([1.0, 1.4]), ["be", "Q"]
        bare = LFBiasPrior.from_survey(survey_params, n_samples=50, seed=0, nugget=0).joint_covariance(zz, names)
        nug = LFBiasPrior.from_survey(survey_params, n_samples=50, seed=0, nugget=0.1).joint_covariance(zz, names)
        diff = nug - bare
        np.testing.assert_allclose(diff, 0.1 * np.diag(np.diag(bare)), atol=1e-14)

    def test_couples_bins(self, forecast, survey_params):
        prior = LFBiasPrior.from_survey(survey_params, n_samples=50, seed=0)
        fisher = forecast.build_bias_prior(["n_evol", "Q"], prior)
        assert np.all(fisher[:2, 2:] != 0)


# ── SelectionPrior ────────────────────────────────────────────────────────────


class TestSelectionPrior:
    def test_single(self, cosmo_funcs):
        prior = SelectionPrior(cosmo_funcs, sigma_n=0.4, sigma_Q=0.1)
        zz = np.array([1.0, 1.5])
        cov = prior.covariance(zz)
        assert prior.components == ["n_evol", "Q"]
        np.testing.assert_allclose(cov[:, 0, 0], 0.4**2)
        np.testing.assert_allclose(cov[:, 1, 1], (0.1 * cosmo_funcs.survey[0].Q(zz)) ** 2)
        np.testing.assert_allclose(cov[:, 0, 1], 0.0)

    def test_split_propagates_measured_pair(self, forecast_mt):
        """(Q_B, Q_F) built from independent Q_T, Q_B: Q_T = r Q_B + (1 - r) Q_F recovers its own sigma, and
        is uncorrelated with Q_B."""
        cf = forecast_mt.cosmo_funcs
        prior = SelectionPrior(cf, sigma_Q=0.05)
        zz = np.array([1.0, 1.4])
        cov = prior.covariance(zz, ["XQ", "YQ"])

        tr = tracers(cf)
        n_B, n_F = tr["X"].n_g(zz), tr["Y"].n_g(zz)
        r = n_B / (n_B + n_F)
        Q_T = r * tr["X"].Q(zz) + (1 - r) * tr["Y"].Q(zz)
        w = np.stack([r, 1 - r], axis=-1)  # Q_T = w . (Q_B, Q_F)
        np.testing.assert_allclose(np.einsum("ki,kij,kj->k", w, cov, w), (0.05 * Q_T) ** 2, rtol=1e-10)
        np.testing.assert_allclose(np.einsum("kj,kj->k", cov[:, 0, :], w), 0.0, atol=1e-12)
        np.testing.assert_allclose(cov[:, 0, 0], (0.05 * tr["X"].Q(zz)) ** 2)

    def test_split_n_evol(self, forecast_mt):
        prior = SelectionPrior(forecast_mt.cosmo_funcs, sigma_n=0.3)
        cov = prior.covariance(np.array([1.2]), ["n_evol", "Xn_evol", "Yn_evol", "XQ"])[0]
        np.testing.assert_allclose(np.diag(cov)[:3], 0.3**2)
        np.testing.assert_allclose(cov[:3, :3] - np.diag(np.diag(cov)[:3]), 0.0)
        np.testing.assert_allclose(cov[:3, 3], 0.0)

    def test_needs_a_split(self, cosmo_funcs):
        """Two tracers that are not a BF_split of one sample have no (Q_T, Q_B) to propagate."""

        class Tracer:
            def __init__(self, t):
                self.t, self.Q, self.n_g = t, cosmo_funcs.survey[0].Q, cosmo_funcs.survey[0].n_g

        class CF:
            multi_tracer = True
            survey = [Tracer(0), Tracer(1)]
            survey_params = [object(), object()]

        with pytest.raises(ValueError):
            SelectionPrior(CF())

    def test_fisher(self, forecast, cosmo_funcs):
        try:
            free = forecast.get_fish(["fNL"], per_bin_params=["n_evol", "Q"], **TERMS).errors[0]
            prior = forecast.get_fish(
                ["fNL"], per_bin_params=["n_evol", "Q"], bias_prior=SelectionPrior(cosmo_funcs), **TERMS
            ).errors[0]
        finally:
            forecast.set_selection_basis([])
        assert prior < free


class TestSamplerOffset:
    """n_evol is sampled as an offset (fiducial 0) - the prior penalty must not divide by its fiducial."""

    @pytest.fixture(scope="class")
    @classmethod
    def lf(cls, forecast, cosmo_funcs):
        pytest.importorskip("cobaya")
        from cosmo_wap.forecast.sampler import Sampler

        sampler = Sampler(
            forecast,
            ["fNL"],
            kernels=[],
            terms=["NPP", "GR2"],
            pkln=[0],
            per_bin_params=["n_evol", "Q"],
            bias_prior=SelectionPrior(cosmo_funcs, sigma_n=0.5, sigma_Q=0.05),
            fisher_covmat=False,
            drag=False,
        )
        yield sampler.info["likelihood"]["bias_prior"], sampler.fiducial
        forecast.set_selection_basis([])

    def test_zero_at_fiducial(self, lf):
        prior, fid = lf
        assert prior["external"](**{p: fid[p] for p in prior["input_params"]}) == pytest.approx(0.0, abs=1e-12)

    def test_one_sigma(self, lf):
        """SelectionPrior is diagonal in (n_evol, Q): a 1-sigma step on either costs exactly 1/2."""
        prior, fid = lf
        fid = {p: fid[p] for p in prior["input_params"]}
        assert fid["n_evol_0"] == 0.0
        assert prior["external"](**dict(fid, n_evol_0=0.5)) == pytest.approx(-0.5)
        assert prior["external"](**dict(fid, Q_0=1.05)) == pytest.approx(-0.5)


# ── GPBiasPrior ───────────────────────────────────────────────────────────────

WIDTHS = {"n_evol": 0.5, "Q": 0.3}
GP_TERMS = dict(per_bin_params=["n_evol", "Q"], **TERMS)  # the session forecast's default (n_evol, Q) basis


@pytest.fixture(scope="module")
def gp():
    return GPBiasPrior(WIDTHS, length=0.3)


class TestGPKernel:
    def test_components(self):
        """An untagged width serves either tracer, a tagged one overrides it for that tracer."""
        prior = GPBiasPrior({"be": 1.0, "Q": 0.5, "YQ": 2.0}, length=0.1)
        assert prior.components == ["be", "Xbe", "Ybe", "Q", "XQ", "YQ"]
        assert (prior.width("Xbe"), prior.width("XQ"), prior.width("YQ")) == (1.0, 0.5, 2.0)

    def test_matern(self):
        """Matern-5/2 in ln(1+z): s^2 at zero separation, (1 + r + r^2/3) exp(-r) at r = sqrt5 dx/ell, and the
        components independent."""
        cov = GPBiasPrior({"be": 2.0, "Q": 0.5}, length=0.2).joint_covariance(np.array([1.0, 1.3]), ["be", "Q"])
        r = np.sqrt(5) * np.log(2.3 / 2.0) / 0.2
        np.testing.assert_allclose(cov[0, 0], 4.0)
        np.testing.assert_allclose(cov[1, 3], 0.25 * (1 + r + r**2 / 3) * np.exp(-r))
        np.testing.assert_allclose(cov[::2, 1::2], 0.0)

    def test_varying_widths(self):
        z = np.array([0.9, 1.1, 1.5])
        gp = GPBiasPrior({"Q": lambda z: 0.1 * (1 + z), "YQ": 0.5}, length=0.2)
        joint = gp.joint_covariance(z, ["YQ", "XQ"])
        s = 0.1 * (1 + z)
        assert joint.shape == (6, 6)
        np.testing.assert_allclose(joint[::2, ::2], 0.25 * gp.correlation(z))
        np.testing.assert_allclose(joint[1::2, 1::2], np.outer(s, s) * gp.correlation(z))
        np.testing.assert_allclose(joint[::2, 1::2], 0)

    @pytest.mark.parametrize("values", [[1, 0], [1, -1], [1, np.inf], [np.nan, 1], [1, 2, 3]])
    def test_bad_width_function(self, values):
        gp = GPBiasPrior({"Q": lambda z: values}, length=0.1)
        with pytest.raises(ValueError, match="width for Q"):
            gp.joint_covariance([1.0, 1.5], ["Q"])

    def test_length_zero_is_constant(self):
        """No correlation length leaves the bins independent - ConstantBiasPrior, through the shared helper."""
        zz, names = np.array([1.0, 1.3, 1.6]), ["be", "Q"]
        gp0 = GPBiasPrior({"be": 1.0, "Q": 0.5}, length=0)
        np.testing.assert_allclose(joint_covariance(gp0, zz, names), joint_covariance(ConstantBiasPrior(), zz, names))

    @pytest.mark.parametrize("length", [-0.1, np.nan, np.inf])
    def test_bad_length(self, length):
        with pytest.raises(ValueError, match="length"):
            GPBiasPrior(WIDTHS, length=length)

    @pytest.mark.parametrize("width", [0, -0.1, np.nan, np.inf])
    def test_bad_width(self, width):
        with pytest.raises(ValueError, match="Q"):
            GPBiasPrior({"Q": width}, length=0.3)

    def test_bad_input(self):
        with pytest.raises(ValueError, match="match no per_bin_params"):  # b_e in the (n_evol, Q) basis
            GPBiasPrior({"be": 1.0, "Q": 0.3}, length=0.3).check_targets(["n_evol", "Q"])


class TestGPFisher:
    """The session forecast has 2 bins - enough for the GP to couple them."""

    def test_fractional_widths(self, forecast):
        cf = forecast.cosmo_funcs
        gp = GPBiasPrior({"n_evol": 0.5, "Q": lambda z: 0.05 * cf.survey[0].Q(z)}, length=0)
        selection = SelectionPrior(cf, sigma_n=0.5, sigma_Q=0.05)
        names = ["Q", "n_evol"]
        np.testing.assert_allclose(
            gp.joint_covariance(forecast.z_mid, names), selection.joint_covariance(forecast.z_mid, names)
        )
        np.testing.assert_allclose(forecast.build_bias_prior(names, gp), forecast.build_bias_prior(names, selection))

    def test_old_keyword(self, forecast, gp):
        np.testing.assert_allclose(
            forecast.build_lf_prior(["Q", "n_evol"], gp), forecast.build_bias_prior(["Q", "n_evol"], gp)
        )
        old = forecast.get_fish(["fNL"], lf_prior=gp, **GP_TERMS)
        new = forecast.get_fish(["fNL"], bias_prior=gp, **GP_TERMS)
        np.testing.assert_allclose(old.fisher_matrix, new.fisher_matrix)
        assert not {"lf_prior", "bias_prior"} & old.config["fish_args"].keys()
        cum = forecast.get_cumulative_fish(["fNL"], lf_prior=gp, **GP_TERMS)
        np.testing.assert_allclose(cum[-1].fisher_matrix, new.fisher_matrix)
        for method in (forecast.get_fish, forecast.get_cumulative_fish):
            with pytest.raises(TypeError, match="only one"):
                method(["fNL"], lf_prior=gp, bias_prior=gp, **GP_TERMS)

    def test_length_zero_is_constant(self, forecast):
        try:
            gp0 = forecast.get_fish(
                ["fNL"], per_bin_params=["be", "Q"], bias_prior=GPBiasPrior({"be": 1.0, "Q": 0.5}, 0), **TERMS
            )
            const = forecast.get_fish(["fNL"], per_bin_params=["be", "Q"], bias_prior=ConstantBiasPrior(), **TERMS)
        finally:
            forecast.set_selection_basis([])
        np.testing.assert_allclose(gp0.fisher_matrix, const.fisher_matrix, rtol=1e-12)

    def test_schur_is_full_matrix(self, forecast, gp):
        """With the bins coupled, the joint Schur complement is the inverse of the full matrix - which has the
        coupling in its cross-bin block."""
        schur = forecast.get_fish(["fNL"], bias_prior=gp, **GP_TERMS)
        full = forecast.get_fish(["fNL"], bias_prior=gp, marginalize_per_bin=False, **GP_TERMS)
        np.testing.assert_allclose(schur.errors[0], full.errors[0], rtol=1e-8)
        names = full.param_list
        assert full.fisher_matrix[names.index("Q[0]"), names.index("Q[1]")] != 0
        indep = forecast.get_fish(["fNL"], bias_prior=GPBiasPrior(WIDTHS, 0), **GP_TERMS)
        assert not np.isclose(schur.errors[0], indep.errors[0], rtol=1e-6)

    def test_list_adds(self, forecast, gp):
        """Two identical GPs are one of width s/sqrt2 - a list adds its prior Fishers."""
        twice = forecast.get_fish(["fNL"], bias_prior=[gp, gp], **GP_TERMS)
        narrow = GPBiasPrior({k: v / np.sqrt(2) for k, v in WIDTHS.items()}, length=0.3)
        np.testing.assert_allclose(
            twice.fisher_matrix, forecast.get_fish(["fNL"], bias_prior=narrow, **GP_TERMS).fisher_matrix, rtol=1e-10
        )

    def test_marginal_of_combined_prior(self, forecast, gp):
        """Only Q has two constraints. Combine them over both bins before dropping either bin."""
        priors = [gp, GPBiasPrior({"Q": WIDTHS["Q"]}, length=0)]
        params = ["b_1", "n_evol", "Q"]
        full = forecast.build_bias_prior(params, priors)
        active = [1, 2, 4, 5]  # b_1 has no prior
        cov = np.linalg.inv(full[np.ix_(active, active)])
        alone = forecast.get_cumulative_fish(["fNL"], bias_prior=priors, cumulative=False, **GP_TERMS)
        for k in range(2):
            sl = slice(2 * k, 2 * k + 2)
            expected = np.zeros((3, 3))
            expected[1:, 1:] = np.linalg.inv(cov[sl, sl])
            np.testing.assert_allclose(forecast.build_bias_prior(params, priors, bins=[k]), expected)
            widths = dict(zip(GP_TERMS["per_bin_params"], np.sqrt(np.diag(cov[sl, sl]))))
            ref = forecast.get_cumulative_fish(["fNL"], bias_prior=GPBiasPrior(widths, 0), cumulative=False, **GP_TERMS)
            np.testing.assert_allclose(alone[k].fisher_matrix, ref[k].fisher_matrix, rtol=1e-10)

    def test_singular_prior(self, forecast):
        with pytest.raises(ValueError, match="GPBiasPrior.*Q.*positive definite"):
            forecast.build_bias_prior(["Q"], GPBiasPrior({"Q": 1.0}, length=1e30))

    def test_cumulative(self, forecast, gp):
        """The last cumulative entry is get_fish; a bin on its own sees the GP's pointwise marginal, which is the
        same as no correlation length."""
        cum = forecast.get_cumulative_fish(["fNL"], bias_prior=gp, **GP_TERMS)
        np.testing.assert_allclose(
            cum[-1].fisher_matrix, forecast.get_fish(["fNL"], bias_prior=gp, **GP_TERMS).fisher_matrix, rtol=1e-10
        )
        alone = forecast.get_cumulative_fish(["fNL"], bias_prior=gp, cumulative=False, **GP_TERMS)
        indep = forecast.get_cumulative_fish(["fNL"], bias_prior=GPBiasPrior(WIDTHS, 0), cumulative=False, **GP_TERMS)
        for a, b in zip(alone, indep):
            np.testing.assert_allclose(a.fisher_matrix, b.fisher_matrix, rtol=1e-10)
        np.testing.assert_allclose(cum[0].fisher_matrix, alone[0].fisher_matrix, rtol=1e-10)

    def test_unmatched_width_fails_fast(self, forecast):
        with pytest.raises(ValueError, match="match no per_bin_params"):
            forecast.get_fish(["fNL"], bias_prior=GPBiasPrior({"be": 1.0, "Q": 0.3}, length=0.3), **GP_TERMS)


class TestGPSampler:
    @pytest.fixture(scope="class")
    @classmethod
    def lf(cls, forecast, gp):
        pytest.importorskip("cobaya")
        from cosmo_wap.forecast.sampler import Sampler

        sampler = Sampler(
            forecast,
            ["fNL"],
            kernels=[],
            terms=["NPP", "GR2"],
            pkln=[0],
            per_bin_params=["n_evol", "Q"],
            bias_prior=gp,
            fisher_covmat=False,
            drag=False,
        )
        yield sampler.info["likelihood"]["bias_prior"], sampler.fiducial
        forecast.set_selection_basis([])

    def test_zero_at_fiducial(self, lf):
        prior, fid = lf
        assert prior["external"](**{p: fid[p] for p in prior["input_params"]}) == pytest.approx(0.0, abs=1e-12)

    def test_joint_quadratic(self, lf, forecast, gp):
        """The penalty is the GP's, with the bins coupled: n_evol an offset, Q an amplitude on its fiducial."""
        prior, _ = lf
        step = {"n_evol_0": 0.2, "Q_0": 1.1, "n_evol_1": -0.1, "Q_1": 0.95}
        assert sorted(prior["input_params"]) == sorted(step)

        z, Q = forecast.z_mid, forecast.cosmo_funcs.survey[0].Q(forecast.z_mid)
        x = np.array([step["n_evol_0"], Q[0] * (step["Q_0"] - 1), step["n_evol_1"], Q[1] * (step["Q_1"] - 1)])
        cov = gp.joint_covariance(z, ["n_evol", "Q"])
        assert prior["external"](**step) == pytest.approx(-0.5 * x @ np.linalg.solve(cov, x), rel=1e-10)
