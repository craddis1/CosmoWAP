"""Tests for cosmo_wap.forecast.Sampler — per-bin nuisance params, multi-tracer and the LF prior.

GR2 is included in `terms` for the multi-tracer cases so the per-bin Q/be amplitudes
actually enter the theory (NPP depends only on b_1).
"""

import numpy as np
import pytest

pytest.importorskip("cobaya")

import cosmo_wap as cw
from cosmo_wap.forecast import FullForecast
from cosmo_wap.forecast.sampler import Sampler
from cosmo_wap.lib import utils
from cosmo_wap.lib.lf_priors import GPBiasPrior, LFBiasPrior


def fid_vals(s):
    return {p: s.fiducial[p] for p in s.param_list}


@pytest.fixture(scope="module")
def sampler_st(forecast):
    return Sampler(
        forecast, ["fNL"], kernels=[], terms=["NPP"], pkln=[0], per_bin_params=["b_1"], fisher_covmat=False, drag=False
    )


@pytest.fixture(scope="module")
def sampler_mt(forecast_mt):
    return Sampler(
        forecast_mt,
        ["fNL"],
        kernels=[],
        terms=["NPP", "GR2"],
        pkln=[0],
        all_tracer=True,
        per_bin_params=["Xb_1", "YQ"],
        fisher_covmat=False,
        drag=False,
    )


# ── single tracer (regression) ───────────────────────────────────────────────


class TestSingleTracerPerBin:
    def test_per_bin_perturbation_moves_likelihood(self, sampler_st):
        v = fid_vals(sampler_st)
        v["b_1_0"] = 1.05
        assert sampler_st.get_likelihood(**v) < -1e-3
        # bias scaling must be fully restored after the perturbed call
        assert abs(sampler_st.get_likelihood(**fid_vals(sampler_st))) < 1e-10

    def test_tracer_prefix_requires_multi_tracer(self, forecast):
        with pytest.raises(ValueError):
            Sampler(
                forecast, ["fNL"], kernels=[], terms=["NPP"], pkln=[0], per_bin_params=["Xb_1"], fisher_covmat=False
            )

    def test_unknown_per_bin_param_raises(self, forecast):
        with pytest.raises(NotImplementedError):
            Sampler(
                forecast, ["fNL"], kernels=[], terms=["NPP"], pkln=[0], per_bin_params=["nonsense"], fisher_covmat=False
            )


# ── term amplitudes & fisher proposal ────────────────────────────────────────


class TestTermAmplitude:
    def test_fiducial_zero_and_amplitude_moves(self, forecast):
        """GR2 sits after fNL in param_list - its theory must be indexed by bin, not parameter position."""
        s = Sampler(forecast, ["fNL", "GR2"], kernels=[], terms=["NPP"], pkln=[0], fisher_covmat=False, drag=False)
        v = fid_vals(s)
        assert abs(s.get_likelihood(**v)) < 1e-10
        v["GR2"] = 1.5
        assert s.get_likelihood(**v) < -1e-6


class TestFisherCovmat:
    def test_unconstrained_param_raises(self, forecast, monkeypatch):
        """An unconstrained param must fail loudly, not poison the proposal covmat."""
        from types import SimpleNamespace

        s = Sampler(forecast, ["fNL"], kernels=[], terms=["NPP"], pkln=[0], fisher_covmat=False, drag=False)
        fake = SimpleNamespace(covariance=np.diag([1e25]), param_list=["fNL"])
        monkeypatch.setattr(s.forecast, "get_fish", lambda *a, **k: fake)
        with pytest.raises(ValueError, match="no constraint"):
            s.get_fisher_covmat()


# ── linked biases: b_phi and b_phi_e ─────────────────────────────────────────


@pytest.fixture(scope="module")
def sampler_linked(forecast):
    return Sampler(
        forecast,
        ["fNL", "A_b_phi_e"],
        kernels=[],
        terms=["NPP", "GR2", "Loc"],
        pkln=[0, 2],
        per_bin_params=["b_phi", "b_phi_e"],
        fisher_covmat=False,
        drag=False,
    )


class TestLinkedBias:
    def test_amplitude_fiducials_are_one(self, sampler_linked):
        for p in ["A_b_phi_e", "b_phi_0", "b_phi_e_0"]:
            assert sampler_linked.fiducial[p] == 1.0

    def test_tighter_prior_than_lum_default(self, sampler_linked):
        """The linked biases get their own narrow prior, not the wide lum-style fallback.

        A +-50x amplitude on b_phi is well outside anything physical and would only cost
        acceptance. Asserted as a property rather than a literal width - that is a tuning
        choice, and pinning the number here is what went stale when it last moved.
        """
        lum_fallback = 100  # the -50..50 width every other per-bin/lum amplitude falls back to
        per_bin = sampler_linked.prior_dict["b_phi_e_0"]["prior"]
        glob = sampler_linked.prior_dict["A_b_phi_e"]["prior"]
        assert per_bin["max"] - per_bin["min"] < lum_fallback
        assert glob == per_bin  # the global amplitude is on the same scale as the per-bin ones

    @pytest.mark.parametrize("param", ["b_phi_0", "b_phi_e_0", "A_b_phi_e"])
    def test_perturbation_moves_likelihood_and_restores(self, sampler_linked, forecast, param):
        """b_phi only enters multiplied by fNL, so perturb around a non-zero fNL for all three."""
        survey = forecast.cosmo_funcs.survey[0]
        before = (survey.be(1.0), survey.loc.b_01(1.0))

        base = fid_vals(sampler_linked) | {"fNL": 5.0}
        logl_base = sampler_linked.get_likelihood(**base)
        assert sampler_linked.get_likelihood(**(base | {param: 1.1})) < logl_base - 1e-8

        # the sampler edits the cached (shared) survey in place - it must undo every edit
        assert (survey.be(1.0), survey.loc.b_01(1.0)) == before
        assert abs(sampler_linked.get_likelihood(**fid_vals(sampler_linked))) < 1e-10

    def test_b_phi_needs_nonzero_fnl(self, sampler_linked):
        """At fNL=0 a per-bin b_phi is invisible - the whole PNG contribution is proportional to fNL."""
        v = fid_vals(sampler_linked)
        assert sampler_linked.get_likelihood(**(v | {"b_phi_0": 1.1})) == pytest.approx(
            sampler_linked.get_likelihood(**v), abs=1e-10
        )

    def test_b_phi_e_also_moves_b_e(self, sampler_linked, forecast):
        """Inside the per-bin context b_phi scales and b_e picks up f(z)/2 of that shift."""
        survey = forecast.cosmo_funcs.survey[0]
        be0, b_phi0 = survey.be(1.0), survey.loc.b_01(1.0)
        f = forecast.cosmo_funcs.f(1.0)

        vals = [1.1 if p == "b_phi_e_0" else sampler_linked.fiducial[p] for p in sampler_linked.param_list]
        with sampler_linked._per_bin_bias(forecast.cosmo_funcs, vals, 0):
            assert survey.loc.b_01(1.0) == pytest.approx(1.1 * b_phi0)
            assert survey.be(1.0) == pytest.approx(be0 + 0.1 * b_phi0 * f / 2)
        assert (survey.be(1.0), survey.loc.b_01(1.0)) == (be0, b_phi0)

    def test_b_phi_leaves_b_e_alone(self, sampler_linked, forecast):
        survey = forecast.cosmo_funcs.survey[0]
        be0, b_phi0 = survey.be(1.0), survey.loc.b_01(1.0)

        vals = [1.1 if p == "b_phi_0" else sampler_linked.fiducial[p] for p in sampler_linked.param_list]
        with sampler_linked._per_bin_bias(forecast.cosmo_funcs, vals, 0):
            assert survey.loc.b_01(1.0) == pytest.approx(1.1 * b_phi0)
            assert survey.be(1.0) == pytest.approx(be0)
        assert (survey.be(1.0), survey.loc.b_01(1.0)) == (be0, b_phi0)


# ── selection functions: (n_evol, Q) ─────────────────────────────────────────


@pytest.fixture(scope="module")
def sampler_n(forecast):
    sampler = Sampler(
        forecast,
        ["fNL"],
        kernels=[],
        terms=["NPP", "GR2"],
        pkln=[0, 2],
        per_bin_params=["n_evol", "Q"],
        fisher_covmat=False,
        drag=False,
    )
    yield sampler
    forecast.set_selection_basis([])  # session fixture - leave it in the default basis


class TestSelectionFunctions:
    def test_fiducial_likelihood_zero(self, sampler_n):
        assert abs(sampler_n.get_likelihood(**fid_vals(sampler_n))) < 1e-10

    def test_n_evol_is_an_offset(self, sampler_n):
        assert sampler_n.fiducial["n_evol_0"] == 0.0 and sampler_n.fiducial["Q_0"] == 1.0
        assert sampler_n.prior_dict["n_evol_0"]["ref"] == 0.0

    def test_n_evol_moves_b_e(self, sampler_n, forecast):
        """n_evol -> n_evol + 0.3: b_e drops by 0.3, Q is untouched."""
        survey = forecast.cosmo_funcs.survey[0]
        be0, Q0, n0 = survey.be(1.0), survey.Q(1.0), survey.n_evol(1.0)

        vals = [0.3 if p == "n_evol_0" else sampler_n.fiducial[p] for p in sampler_n.param_list]
        with sampler_n._per_bin_bias(forecast.cosmo_funcs, vals, 0):
            assert survey.n_evol(1.0) == pytest.approx(n0 + 0.3)
            assert survey.be(1.0) == pytest.approx(be0 - 0.3)
            assert survey.Q(1.0) == pytest.approx(Q0)
        assert (survey.be(1.0), survey.Q(1.0), survey.n_evol(1.0)) == (be0, Q0, n0)

    def test_Q_at_fixed_n_evol(self, sampler_n, forecast):
        """Q -> 1.1 Q at fixed n_evol: b_e drops by c_Q of the shift."""
        survey = forecast.cosmo_funcs.survey[0]
        be0, Q0, n0 = survey.be(1.0), survey.Q(1.0), survey.n_evol(1.0)
        cQ = survey.c_Q(1.0)

        vals = [1.1 if p == "Q_0" else sampler_n.fiducial[p] for p in sampler_n.param_list]
        with sampler_n._per_bin_bias(forecast.cosmo_funcs, vals, 0):
            assert survey.Q(1.0) == pytest.approx(1.1 * Q0)
            assert survey.be(1.0) == pytest.approx(be0 - cQ * 0.1 * Q0)
            assert survey.n_evol(1.0) == pytest.approx(n0)
        assert (survey.be(1.0), survey.Q(1.0)) == (be0, Q0)

    def test_jacobian(self, sampler_n, forecast):
        """n_evol is an offset in absolute units already; Q an amplitude on Q(z_mid)."""
        z = forecast.z_mid[0]
        jac = sampler_n._bias_jacobian(["n_evol[0]", "Q[0]"])
        np.testing.assert_allclose(jac, [1.0, forecast.cosmo_funcs.survey[0].Q(z)])

    def test_be_basis_amplitude(self, forecast):
        """A per-bin b_e amplitude on a tracer storing n_evol: b_e -> 1.1 b_e via n_evol, Q at fixed b_e."""
        sampler = Sampler(
            forecast,
            ["fNL"],
            kernels=[],
            terms=["NPP", "GR2"],
            pkln=[0, 2],
            per_bin_params=["be", "Q"],
            fisher_covmat=False,
            drag=False,
        )
        forecast.set_selection_basis([])
        survey = forecast.cosmo_funcs.survey[0]
        be0, Q0 = survey.be(1.0), survey.Q(1.0)
        for name, check in [
            ("be_0", lambda: survey.be(1.0) == pytest.approx(1.1 * be0)),
            ("Q_0", lambda: survey.be(1.0) == pytest.approx(be0)),
        ]:
            vals = [1.1 if p == name else sampler.fiducial[p] for p in sampler.param_list]
            with sampler._per_bin_bias(forecast.cosmo_funcs, vals, 0):
                assert check()
        assert (survey.be(1.0), survey.Q(1.0)) == (be0, Q0)


# ── multi-tracer per-bin params ──────────────────────────────────────────────


class TestMultiTracerPerBin:
    def test_prefixed_params_inherit_base_prior(self, sampler_mt):
        assert sampler_mt.prior_dict["Xb_1_0"]["prior"] == {"min": 0.8, "max": 1.2}  # tight b_1 prior
        assert sampler_mt.prior_dict["YQ_0"]["prior"] == {"min": -50, "max": 50}  # wide selection-function prior

    def test_tracer_specific_perturbations(self, sampler_mt):
        v = fid_vals(sampler_mt)
        v["Xb_1_0"] = 1.05
        l_x = sampler_mt.get_likelihood(**v)
        v = fid_vals(sampler_mt)
        v["YQ_0"] = 1.5
        l_y = sampler_mt.get_likelihood(**v)
        assert l_x < -1e-3
        assert l_y < -1e-6
        assert not np.isclose(l_x, l_y)
        # bias scaling must be fully restored after the perturbed calls
        assert abs(sampler_mt.get_likelihood(**fid_vals(sampler_mt))) < 1e-10

    def test_tracer_views_are_reused_across_calls(self, sampler_mt):
        """The per-combination views must be the same objects at an unchanged cosmology.

        They are cached on the cosmology object rather than rebuilt per likelihood call,
        because each rebuild is a fresh utils.copy and id(cosmo_funcs) is part of the bk
        coefficient-table cache key - rebuilding them makes every table lookup miss, so
        under all_tracer the tables get built, used once and discarded on every call.
        Nothing about the answer changes when that happens, only the cost, so this needs
        asserting rather than leaving to a timing to notice.
        """
        vals = [sampler_mt.fiducial[p] for p in sampler_mt.param_list]
        cf_a = sampler_mt.update_cosmo_funcs(vals)
        cf_b = sampler_mt.update_cosmo_funcs(vals)
        assert cf_a is cf_b
        assert cf_a.cf_mat_bk is cf_b.cf_mat_bk
        assert cf_a.cf_mat_bk[0][0][1] is cf_b.cf_mat_bk[0][0][1]
        assert cf_a.cf_mat[0][1] is cf_b.cf_mat[0][1]

        # moving a non-cosmology parameter is exactly the fast step the cache exists for,
        # so it too must land on the views already built
        moved = list(vals)
        moved[sampler_mt.param_list.index("fNL")] = vals[sampler_mt.param_list.index("fNL")] + 1.0
        assert sampler_mt.update_cosmo_funcs(moved).cf_mat_bk is cf_a.cf_mat_bk

    def test_fisher_proposal_covmat_with_per_bin(self, forecast_mt):
        """The proposal covmat covers the per-bin params jointly, not marginalised out.

        The global block is the same either way (it is the Schur complement), so carrying the
        per-bin block costs nothing and hands cobaya their real scales and correlations instead
        of the flat per_bin_bounds widths it would otherwise fall back to. Rows are ordered
        [globals, bin 0, bin 1, ...], so match on names rather than position.
        """
        s = Sampler(
            forecast_mt,
            ["Y_b_1"],
            kernels=[],
            terms=["NPP", "GR2"],
            pkln=[0],
            all_tracer=True,
            per_bin_params=["Xb_1", "YQ"],
            fisher_covmat=False,
            drag=False,
        )
        covmat, params = s.get_fisher_covmat()
        assert set(params) == {"Y_b_1", *s.per_bin_names}
        assert covmat.shape == (len(params), len(params))
        assert np.all(np.isfinite(covmat)) and np.all(np.linalg.eigvalsh(covmat) > 0)
        # the reason for carrying them: they are correlated with the global param, which a
        # diagonal proposal width cannot express
        sig = np.sqrt(np.diag(covmat))
        assert np.max(np.abs((covmat / np.outer(sig, sig))[0, 1:])) > 0.1

    def test_fisher_matches_likelihood_curvature(self, forecast_mt):
        """Fisher and likelihood contract the complex data vector the same way. LP in cov_terms makes the
        even-odd covariance complex - d1^T C^-1 conj(d2) in the Fisher put A_Q 0.8% above the chi2's curvature."""
        args = dict(terms=None, kernels=["N", "LP"], cov_terms=["N", "LP"], pkln=[0, 1, 2], all_tracer=True)
        s = Sampler(forecast_mt, ["A_Q"], fisher_covmat=False, drag=False, **args)
        assert np.abs(s.inv_covs[0]["pk"].imag).max() > 0
        fish = forecast_mt.get_fish(["A_Q"], verbose=False, **args)
        eps = 1e-2
        curv = -np.mean([s.get_likelihood(A_Q=1 + e) for e in (eps, -eps)]) * 2 / eps**2
        assert curv == pytest.approx(fish.fisher_matrix[0, 0], rel=1e-4)

    def test_fisher_proposal_unconstrained_raises(self, sampler_mt):
        """fNL carries no information in this tiny forecast - must raise, not return a garbage covmat."""
        with pytest.raises(ValueError, match="no constraint"):
            sampler_mt.get_fisher_covmat()

    def test_bk_multipole_ordering(self, forecast_mt):
        """Multi-tracer bk theory vector must be l-major to match the data/covariance
        ordering — a tracer-major theory vector gives a nonzero fiducial likelihood."""
        s = Sampler(
            forecast_mt,
            ["fNL"],
            kernels=[],
            terms=["NPP"],
            pkln=None,
            bkln=[0, 1],
            all_tracer=True,
            fisher_covmat=False,
            drag=False,
        )
        assert abs(s.get_likelihood(**fid_vals(s))) < 1e-10


# ── multi-tracer LF prior ────────────────────────────────────────────────────


class TestMultiTracerLFPrior:
    @pytest.fixture(scope="class")
    @classmethod
    def sampler_lf(cls, forecast_mt):
        bias_prior = LFBiasPrior.from_survey(forecast_mt.cosmo_funcs.survey_params[0], n_samples=200, seed=0)
        return Sampler(
            forecast_mt,
            ["fNL"],
            kernels=[],
            terms=["NPP", "GR2"],
            pkln=[0],
            all_tracer=True,
            per_bin_params=["Xbe", "XQ", "Ybe", "YQ"],
            bias_prior=bias_prior,
            fisher_covmat=False,
            drag=False,
        )

    def test_prior_registered_over_per_bin_names(self, sampler_lf):
        lf = sampler_lf.info["likelihood"]["bias_prior"]
        assert sorted(lf["input_params"]) == sorted(sampler_lf.per_bin_names)

    def test_prior_zero_at_fiducial_and_penalises(self, sampler_lf):
        lf = sampler_lf.info["likelihood"]["bias_prior"]
        fid = {p: 1.0 for p in lf["input_params"]}
        assert abs(lf["external"](**fid)) < 1e-12
        pert = dict(fid, Xbe_0=1.5)
        assert lf["external"](**pert) < 0

    def test_fiducial_likelihood_zero(self, sampler_lf):
        assert abs(sampler_lf.get_likelihood(**fid_vals(sampler_lf))) < 1e-10

    def test_jacobian_per_tracer(self, sampler_lf, forecast_mt):
        """A 'Y' amplitude scales the faint tracer, so it converts by the faint fiducial - not survey[0]'s."""
        z = forecast_mt.z_mid
        X, Y = sampler_lf._get_tracer("X"), sampler_lf._get_tracer("Y")
        jac = sampler_lf._bias_jacobian(["XQ[0]", "YQ[0]", "Xbe[1]", "Ybe[1]"])
        np.testing.assert_allclose(jac, [X.Q(z[0]), Y.Q(z[0]), X.be(z[1]), Y.be(z[1])])
        assert not np.isclose(jac[0], jac[1])


# ── numeric-mu kernels ───────────────────────────────────────────────────────


class TestKernels:
    """The kernel signal must enter the data vector exactly once, whatever `terms` holds.

    Added once per analytic term - each one reaching the term branch of
    five_point_stencil with kernels still in kwargs - the fiducial likelihood would only
    be zero for a single term.
    """

    KERNELS = ["N", "LP", "I"]
    ARGS = dict(pkln=[0, 1], bkln=None, fisher_covmat=False, drag=False)

    @pytest.mark.parametrize("terms", [None, ["WAGR"], ["WAGR", "RRGR"], ["WAGR", "RRGR", "Loc"]])
    def test_fiducial_likelihood_zero(self, forecast, terms):
        """terms=None is the kernels-only model - the signal is the kernels alone."""
        s = Sampler(forecast, ["fNL"], terms=terms, kernels=self.KERNELS, **self.ARGS)
        assert abs(s.get_likelihood(**fid_vals(s))) < 1e-10

    def test_analytic_and_kernel_parts_add(self, forecast):
        """data(terms+kernels) - data(kernels only) == data(terms only) - i.e. one kernel copy."""
        terms = ["WAGR", "RRGR"]
        d_both = Sampler(forecast, ["fNL"], terms=terms, kernels=self.KERNELS, **self.ARGS).data[0]
        d_kern = Sampler(forecast, ["fNL"], terms=None, kernels=self.KERNELS, **self.ARGS).data[0]
        d_terms = Sampler(forecast, ["fNL"], kernels=[], terms=terms, **self.ARGS).data[0]

        for i in range(forecast.N_bins):
            # WAGR/RRGR have no dipole, so l=1 subtracts two equal kernel rows - atol floors that noise
            atol = 1e-12 * np.abs(d_both[i]["pk"]).max()
            np.testing.assert_allclose(d_both[i]["pk"] - d_kern[i]["pk"], d_terms[i]["pk"], rtol=1e-10, atol=atol)


class TestBkKernels:
    """bk_kernels, the bispectrum's numeric-mu kernels - also entering once, as TestKernels."""

    ARGS = dict(pkln=None, bkln=[0, 1, 2], fisher_covmat=False, drag=False)

    @pytest.fixture(autouse=True)
    def coarse_cov(self, forecast, forecast_mt, monkeypatch):
        """the covariance's quadrature enters none of these - and was most of their time at the default 24 x 24"""
        for fc in (forecast, forecast_mt):
            for attr in ("n_mu", "n_phi"):
                monkeypatch.setattr(fc, attr, 8)

    def test_matches_analytic(self, forecast):
        """['N'] is the analytic NPP computed numerically."""
        numeric = Sampler(forecast, ["fNL"], terms=None, bk_kernels=["N"], **self.ARGS).data[0]
        analytic = Sampler(forecast, ["fNL"], kernels=[], terms=["NPP"], **self.ARGS).data[0]
        for i in range(forecast.N_bins):
            # NPP has no dipole, where the quadrature leaves cancellation noise - atol floors it
            atol = 1e-12 * np.abs(analytic[i]["bk"]).max()
            np.testing.assert_allclose(numeric[i]["bk"], analytic[i]["bk"], rtol=1e-8, atol=atol)

    @pytest.mark.parametrize("fc_name", ["forecast", "forecast_mt"])
    def test_fiducial_likelihood_zero(self, fc_name, request):
        """A term amplitude adds its term alone - the kernels are already in the base vector."""
        fc = request.getfixturevalue(fc_name)
        s = Sampler(fc, ["GR2"], terms=None, bk_kernels=["N", "LP"], all_tracer=fc_name == "forecast_mt", **self.ARGS)
        assert abs(s.get_likelihood(**fid_vals(s))) < 1e-10

    def test_bkln_without_bk_signal_raises(self, forecast):
        with pytest.raises(ValueError, match="No bk signal"):
            Sampler(forecast, ["fNL"], terms=None, kernels=["I"], **self.ARGS)  # 'I' has to be named in bk_kernels

    def test_bk_kernels_follow_kernels(self, forecast):
        """bk_kernels defaults to the local kernels."""
        s = Sampler(forecast, ["fNL"], kernels=["N", "LP", "I"], **self.ARGS)
        assert s.bk_kernels == ["N", "LP"]

    def test_bk_mu_grid(self, forecast, monkeypatch):
        """bk_mu_grid reaches the data vector, the theory and the Fisher proposal, defaulting to 8 x 8 - which
        matches get_multipoles' 16 x 16, as local kernels without FoG are exact on it."""
        import cosmo_wap.numeric_mu.bk as numeric_mu_bk

        grids = set()
        get_multipoles = numeric_mu_bk.get_multipoles

        def spy(*args, n_mu=16, n_phi=16, **kwargs):
            grids.add((n_mu, n_phi))
            return get_multipoles(*args, n_mu=n_mu, n_phi=n_phi, **kwargs)

        monkeypatch.setattr(numeric_mu_bk, "get_multipoles", spy)
        args = dict(terms=None, bk_kernels=["N", "LP", "Loc"], **self.ARGS)
        coarse = Sampler(forecast, ["fNL_loc"], **args)
        coarse.get_likelihood(**{**fid_vals(coarse), "fNL_loc": 1.0})
        assert grids == {(8, 8)}
        grids.clear()
        assert coarse.get_fisher_covmat()[0] is not None  # it returns (None, None) on failure
        assert grids == {(8, 8)}

        fine = Sampler(forecast, ["fNL_loc"], bk_mu_grid=[16, 16], **args)
        assert (16, 16) in grids
        for i in range(forecast.N_bins):
            atol = 1e-12 * np.abs(fine.data[0][i]["bk"]).max()
            np.testing.assert_allclose(coarse.data[0][i]["bk"], fine.data[0][i]["bk"], rtol=1e-10, atol=atol)


# ── PNG bias amplitudes ──────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def sampler_png(forecast):
    """b_11 only enters the bispectrum, so this one carries a bk block."""
    return Sampler(
        forecast,
        ["fNL_loc", "A_loc_b_11"],
        kernels=[],
        terms=["NPP"],
        pkln=[0],
        bkln=[0],
        bk_terms=["NPP", "Loc"],
        fisher_covmat=False,
        drag=False,
    )


class TestPNGAmplitudeBias:
    def test_amplitude_fiducial_is_one(self, sampler_png):
        assert sampler_png.fiducial["A_loc_b_11"] == 1.0

    def test_perturbation_moves_likelihood_and_restores(self, sampler_png, forecast):
        """b_11 enters multiplied by fNL, so perturb around a non-zero one."""
        survey = forecast.cosmo_funcs.survey[0]
        before = (survey.loc.b_01(1.0), survey.loc.b_11(1.0))

        base = fid_vals(sampler_png) | {"fNL_loc": 20.0}
        logl_base = sampler_png.get_likelihood(**base)
        assert sampler_png.get_likelihood(**(base | {"A_loc_b_11": 1.5})) != pytest.approx(logl_base, abs=1e-8)

        # the sampler edits the cached (shared) survey in place - b_01 must be left alone
        assert (survey.loc.b_01(1.0), survey.loc.b_11(1.0)) == before
        assert abs(sampler_png.get_likelihood(**fid_vals(sampler_png))) < 1e-10

    def test_scales_b11_only(self, sampler_png, forecast):
        """Inside the amplitude context only loc.b_11 moves - not b_01, not the other shapes."""
        survey = forecast.cosmo_funcs.survey[0]
        b_01, b_11 = survey.loc.b_01(1.0), survey.loc.b_11(1.0)

        vals = [1.5 if p == "A_loc_b_11" else sampler_png.fiducial[p] for p in sampler_png.param_list]
        with sampler_png._amplitude_bias(forecast.cosmo_funcs, vals):
            assert survey.loc.b_11(1.0) == pytest.approx(1.5 * b_11)
            assert survey.loc.b_01(1.0) == pytest.approx(b_01)
        assert (survey.loc.b_01(1.0), survey.loc.b_11(1.0)) == (b_01, b_11)

    def test_every_shape_and_order_has_a_prior(self, sampler_png, forecast):
        for p in forecast.png_amp_bias:
            assert sampler_png.prior_dict[p]["ref"] == 1


# ── Planck prior ─────────────────────────────────────────────────────────────


class TestPlanckPrior:
    @pytest.mark.parametrize("bao", [True, "bao"])
    def test_prior_likelihood(self, forecast, bao):
        s = Sampler(
            forecast,
            ["fNL", "Omega_m", "h"],
            kernels=[],
            terms=["NPP"],
            pkln=[0],
            planck_prior=bao,
            fisher_covmat=False,
        )
        lik = s.info["likelihood"]["planck_prior"]
        assert lik["input_params"] == ["Omega_m", "h"]
        fid = {p: getattr(s.cosmo_funcs, p) for p in ("Omega_m", "h")}
        assert lik["external"](**fid) == pytest.approx(0)
        cov, _ = s.planck_cov(bao=bao == "bao")
        # a 1 sigma step in Omega_m alone, against the degeneracy with h, costs more than 1/2
        step = {**fid, "Omega_m": fid["Omega_m"] + np.sqrt(cov[0, 0])}
        assert lik["external"](**step) < -0.5

    def test_bad_flag_raises(self, forecast):
        with pytest.raises(ValueError, match="planck_prior"):
            Sampler(forecast, ["fNL"], kernels=[], terms=["NPP"], pkln=[0], planck_prior="cmb", fisher_covmat=False)


# ── save / load ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["lf", "gp", "both"])
def test_selection_prior_reused_and_saved(forecast, tmp_path, monkeypatch, kind):
    """One LF draw for proposal and likelihood, including when combined with a GP. No redraw on load."""
    draws = []
    from_survey = LFBiasPrior.from_survey

    def draw(survey):
        draws.append(from_survey(survey, n_samples=50, seed=len(draws)))
        return draws[-1]

    monkeypatch.setattr(LFBiasPrior, "from_survey", staticmethod(draw))
    gp = GPBiasPrior({"Q": lambda z: 0.1 * (1 + z)}, length=0.2)
    s = Sampler(
        forecast,
        ["fNL"],
        kernels=[],
        terms=["NPP", "GR2", "Loc"],
        pkln=[0, 2],
        per_bin_params=["n_evol", "Q"],
        bias_prior={"lf": True, "gp": gp, "both": [True, gp]}[kind],
    )
    s.samples_df = None
    path = tmp_path / "selection.pkl"
    s.save(path)
    loaded = Sampler.load(path, forecast)
    before = s.info["likelihood"]["bias_prior"]
    after = loaded.info["likelihood"]["bias_prior"]
    assert after["input_params"] == before["input_params"]
    step = {p: s.fiducial[p] for p in before["input_params"]}
    step.update(Q_0=1.1, Q_1=0.95)
    assert after["external"](**step) == before["external"](**step) < 0
    proposal, names = loaded.get_fisher_covmat()
    assert names == s.info["sampler"]["mcmc"]["covmat_params"]
    np.testing.assert_allclose(proposal, s.info["sampler"]["mcmc"]["covmat"])
    assert len(draws) == (0 if kind == "gp" else 1)

    monkeypatch.setattr(forecast, "z_mid", forecast.z_mid + 0.01)
    with pytest.raises(ValueError, match="redshift"):
        Sampler.load(path, forecast)


def test_legacy_bias_prior(forecast, tmp_path):
    gp = GPBiasPrior({"Q": 0.3}, length=0.2)
    args = dict(kernels=[], terms=["NPP", "GR2"], pkln=[0], per_bin_params=["Q"], fisher_covmat=False)
    old = forecast.sampler(["fNL"], lf_prior=gp, **args)
    new = forecast.sampler(["fNL"], bias_prior=gp, **args)
    assert old.lf_prior is new.bias_prior is gp
    assert "lf_prior" not in new.info["likelihood"]
    assert "bias_prior" not in old.info["likelihood"]
    with pytest.raises(TypeError, match="only one"):
        forecast.sampler(["fNL"], lf_prior=gp, bias_prior=gp, **args)

    old.samples_df = None
    path = tmp_path / "old_prior.pkl"
    old.save(path)
    restored = Sampler.load(path, forecast)
    step = dict(Q_0=1.1, Q_1=0.9)
    expected = new.info["likelihood"]["bias_prior"]["external"](**step)
    assert restored.info["likelihood"]["lf_prior"]["external"](**step) == expected < 0


def test_load_old_save_keeps_no_kernels(forecast, tmp_path):
    """Saves from before kernels defaulted to ['N'] have kernels=None for none - load must not add the default."""
    import pickle

    s = Sampler(forecast, ["fNL"], kernels=[], terms=["NPP", "Loc"], pkln=[0], fisher_covmat=False, drag=False)
    s.samples_df = None  # only set by a run
    path = tmp_path / "old.pkl"
    s.save(path)
    with open(path, "rb") as f:
        saved = pickle.load(f)
    saved.pop("bias_prior")
    with open(path, "wb") as f:
        pickle.dump({**saved, "kernels": None, "bk_kernels": None}, f)

    loaded = Sampler.load(path, forecast)
    assert "bias_prior" not in loaded.info["likelihood"]
    assert loaded.kernels == [] and loaded.bk_kernels == []
    assert loaded.get_fisher_covmat()[0] is not None  # the proposal Fisher rebuilds the same analytic model


def test_nonlin_reaches_rebuilt_cosmology(cosmo):
    """nonlin=True with a sampled cosmology: the theory takes the halofit P(k) of the data, so the likelihood is 0 at
    the fiducial"""
    cf = cw.ClassWAP(cosmo, cw.SurveyParams.Euclid(cosmo), verbose=False)  # FullForecast(nonlin) sets it on cf
    fc = FullForecast(cf, kmax_func=0.15, N_bins=1, nonlin=True)
    s = Sampler(fc, ["n_s"], kernels=[], terms=["NPP"], pkln=[0, 2], fisher_covmat=False)
    assert s.update_cosmo_funcs([s.fiducial["n_s"]]).nonlin
    assert s.get_likelihood(**fid_vals(s)) == pytest.approx(0, abs=1e-2)


class TestSampledCosmology:
    @pytest.fixture(scope="class")
    def make(self, cosmo):
        """Sampler of param_list on one bin, on a fresh ClassWAP"""

        def _make(param_list, **kwargs):
            cf = cw.ClassWAP(cosmo, cw.SurveyParams.Euclid(cosmo), verbose=False)
            fc = FullForecast(cf, kmax_func=0.1, N_bins=1)
            return Sampler(fc, param_list, kernels=["N", "LP"], pkln=[0, 1, 2], fisher_covmat=False, **kwargs)

        return _make

    @pytest.mark.parametrize("param", ["sigma8", "w0", "wa", "gamma"])
    def test_likelihood_peaks_at_fiducial(self, make, param):
        s = make([param])
        fid, step = s.fiducial[param], s.prior_dict[param]["proposal"]
        peak = s.get_likelihood(**{param: fid})
        assert peak == pytest.approx(0, abs=1e-2)
        assert max(s.get_likelihood(**{param: fid + h}) for h in (-step, step)) < peak

    def test_uncomputable_cosmology_is_rejected(self, make):
        s = make(["w0", "wa"])
        assert s.get_likelihood(w0=-0.5, wa=0.6) == -np.inf  # w0 + wa > 0
        assert np.isfinite(s.get_likelihood(w0=-0.5, wa=0.45))  # only halofit fails here

    def test_gamma_moves_the_betas(self, make):
        """betas built on the fiducial f are not kept"""
        s = make(["gamma"])
        s.cosmo_funcs.get_beta_funcs(1.2)
        cf = s.update_cosmo_funcs([0.7])
        fresh = make(["gamma"]).cosmo_funcs
        fresh.set_growth_index(0.7)
        np.testing.assert_allclose(cf.get_beta_funcs(1.2)[:2], fresh.get_beta_funcs(1.2)[:2], rtol=1e-12)
        assert not np.allclose(cf.get_beta_funcs(1.2)[0], s.cosmo_funcs.get_beta_funcs(1.2)[0], rtol=1e-3)

    def test_global_bias_error(self, make):
        with pytest.raises(ValueError, match="A_b_1"):
            make(["b_1"])

    @pytest.mark.parametrize("refit_HOD", [False, True])
    def test_model_options_shared(self, make, refit_HOD):
        s = make(["n_s"], refit_HOD=refit_HOD)
        s.cosmo_funcs.growth2 = s.cosmo_funcs.full_betas = True
        cf = s.update_cosmo_funcs([0.97])
        assert cf.growth2 and cf.full_betas

    def test_priors_survive_save(self, make, tmp_path):
        s = make(["n_s", "A_b_1"], planck_prior=True, priors={"A_b_1": (1.0, 0.01)})
        s.samples_df = None  # only set by a run
        s.save(tmp_path / "s.pkl")
        loaded = Sampler.load(tmp_path / "s.pkl", s.forecast)
        assert loaded.info["params"] == s.info["params"]
        assert "planck_prior" in loaded.info["likelihood"]


def test_emulator_rejects_dark_energy():
    with pytest.raises(NotImplementedError, match="LCDM"):
        utils.get_cosmo(emulator=True, w0=-0.9)
