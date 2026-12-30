"""
Main frontend forecasting class for forecasts over full surveys not just single bin
"""

from __future__ import annotations

import inspect
import logging

# from numpy.typing import ArrayLike
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from scipy.linalg import block_diag, solve
from tqdm import tqdm

logger = logging.getLogger(__name__)

import cosmo_wap as cw
from cosmo_wap.lib import lf_priors, utils

from . import triangle_bins
from .amplitudes import KERNEL_NAMES, as_list, resolve_signal, validate_kernel_amplitudes
from .core import BkForecast, Forecast, PkForecast, contract, joint_inv_cov
from .covariances import WoodburyInvCov
from .fisher import FisherMat
from .fisher_list import FisherList
from .sampler import Sampler

if TYPE_CHECKING:
    from cosmo_wap.main import ClassWAP


class FullForecast:
    def __init__(
        self,
        cosmo_funcs: ClassWAP,
        kmax_func: float | Callable | None = None,
        s_k: int = 2,
        nonlin: bool = False,
        N_bins: int | None = None,
        bkmax_func: float | Callable | None = None,
        WS_cut: bool = False,
        n_mu: int = 24,  # covariance quadrature - 8 left a 2e-3 error, 24 reaches machine precision
        n_phi: int = 24,
        cov_ng: bool = False,
        ng_kwargs: dict | None = None,
        all_m: bool = False,
        radial_window: bool = False,
        bin_avg: bool | str = True,
    ) -> None:
        """
        Do full survey forecast over redshift bins
        First get relevant redshifts and ks for each redshift bin
        Calls BkForecast and PkForecast which compute for particular bin
        cov_ng: add the non-Gaussian covariance - BB (with its PT partner) to the bispectrum's and, with pk and bk
            together, their cross-covariance. Couples bins - see covariances.BBCovBk and PBCov
        ng_kwargs: passed to BBCovBk with cov_ng - its quadrature n_mu, n_psi, n_delta and n_avg
        all_m: bispectrum multipoles with every m = 0..l for each l in bkln - the m > 0 ones need bk_kernels,
            see BkForecast.multipoles
        radial_window: the pk signal's integrated kernels (e.g. 'I') as each bin sees them, through its radial depth -
            see numeric_mu.pk.get_int_window. The covariance always takes them so; the bk signal never does yet
        bin_avg: the triangles each bispectrum bin is evaluated on - see forecast.triangle_bins. True ('effective'):
            the signal, its derivatives and Gaussian covariance on each bin's effective triangle (the mean sorted sides
            of its triangles, 1908.01774), and the B in BBCovBk averaged over the bin. 'exact': the signal and its
            derivatives averaged over 64 nodes a bin instead, ~64x their cost - the covariances as True. False
            ('centre'): all on the bin centres. The pk signal, its derivatives and covariance follow: averaged over each
            k-shell's modes with True or 'exact', on its centre with False - see PkForecast.bin_mean. Through BBCovBk's
            n_avg, so ng_kwargs n_avg=0 also puts the pk signal and C_PP on the centres, as PBCov's P
        """

        # get number of redshift bins survey is split into for forecast...
        if not N_bins:
            N_bins = round((cosmo_funcs.z_max - cosmo_funcs.z_min) * 10)
        self.N_bins = N_bins

        z_lims = np.linspace(cosmo_funcs.z_min, cosmo_funcs.z_max, N_bins + 1)
        self.z_mid = (z_lims[:-1] + z_lims[1:]) / 2  # get bin centers
        self.z_bins = np.column_stack((z_lims[:-1], z_lims[1:]))

        if kmax_func is None:  # k -limit of analysis
            kmax_func = 0.1  # 0.1 *cosmo_funcs.h*(1+zz)**(2/(2+cosmo_funcs.n_s]))

        self.k_max_list = self.get_kmax_list(kmax_func)

        if bkmax_func is None:  # allow for different kmax for the bispectrum
            self.bk_max_list = self.k_max_list
        else:
            self.bk_max_list = self.get_kmax_list(bkmax_func)

        self.kmax_func = kmax_func
        self.bkmax_func = bkmax_func

        self.s_k = s_k
        self.WS_cut = WS_cut  # cut scales where WS expansion breaks down
        self.stencil = 5  # finite-diff order for parameter derivatives - overridden by get_fish

        # basically we dont have an amazing system of including nonlinear effects
        # so now whether they use the halofit pk it is defined by the cosmo_funcs attribute so we just turn it off and on again if we need to
        if nonlin:
            cosmo_funcs = utils.copy(cosmo_funcs)
            cosmo_funcs.nonlin = True
        self.nonlin = nonlin
        self.cosmo_funcs = cosmo_funcs

        # for covariances - need to increase when included integrated effects
        self.n_mu = n_mu
        self.n_phi = n_phi
        self.cov_ng = cov_ng
        self.ng_kwargs = ng_kwargs or {}
        self.all_m = all_m
        self.radial_window = radial_window
        self.bin_avg = triangle_bins.option(bin_avg)  # 'centre', 'effective' or 'exact'

        self.cf_mat = self.setup_multitracer()
        self.cf_mat_bk = self.setup_multitracer_bk()
        self.set_bias_placeholders()

    def settings(self) -> dict[str, Any]:
        """Every FullForecast argument of this forecast but cosmo_funcs - FullForecast(cf, **settings()) is the same
        forecast for another survey or cosmology, as get_fish_list and the Sampler's mock data build them"""
        return {
            "kmax_func": self.kmax_func,
            "s_k": self.s_k,
            "nonlin": self.nonlin,
            "N_bins": self.N_bins,
            "bkmax_func": self.bkmax_func,
            "WS_cut": self.WS_cut,
            "n_mu": self.n_mu,
            "n_phi": self.n_phi,
            "cov_ng": self.cov_ng,
            "ng_kwargs": self.ng_kwargs,
            "all_m": self.all_m,
            "radial_window": self.radial_window,
            "bin_avg": self.bin_avg,
        }

    def set_bias_placeholders(self) -> None:
        """define lists of bias parameters for forecasting"""
        self.biases = ["b_1", "be", "Q", "b_2", "g_2", "n_evol"]
        self.additive_bias = ["n_evol"]  # crosses zero (at the peak of N(z)) - stepped and sampled as an offset
        self.amp_bias = [
            "A_b_1",
            "X_b_1",
            "Y_b_1",
            "X_be",
            "X_Q",
            "Y_be",
            "Y_Q",
            "A_be",
            "A_Q",
            "X_b_2",
            "Y_b_2",
            "A_b_2",
        ]
        # nuisances shifting more than one survey function at once (see utils.LINKED_BIAS_TARGETS) -
        # b_phi is survey.loc.b_01, b_phi_e moves b_phi and b_e (the latter weighted by f/2) together.
        # Allowed per bin, or globally through their amplitudes
        self.linked_bias = ["b_phi", "b_phi_e"]
        self.be_basis = False  # set per call - see set_selection_basis
        self.linked_amp_bias = ["A_b_phi_e", "X_b_phi_e", "Y_b_phi_e"]
        # {tracer}_{shape}_{bias}, e.g. A_loc_b_11 - X/Y for one tracer of a split, A for both.
        # The eq/orth shapes only exist on the survey with compute_bias=True (see ClassWAP.get_PNG_bias).
        self.png_amp_bias = [
            f"{tracer}_{shape}_{bias}"
            for shape in ("loc", "eq", "orth")
            for bias in ("b_01", "b_11")
            for tracer in ("X", "Y", "A")
        ]

    def get_kmax_list(self, kmax_func: float | Callable) -> np.ndarray:
        """Get list of k_max"""
        if callable(
            kmax_func
        ):  # is it a function - if not then it just constant (or an array if you really wanted it to be)
            return kmax_func(self.z_mid)
        else:
            return np.ones_like(self.z_mid) * kmax_func

    @staticmethod
    def _tracer_view(cosmo_funcs: ClassWAP, idx: tuple[int, ...]) -> ClassWAP:
        """A cosmo_funcs view onto the tracer combination `idx` (positions in cosmo_funcs.survey)."""
        cf = utils.copy(cosmo_funcs)
        cf.survey = [cosmo_funcs.survey[i] for i in idx]
        # these are indexed by position in survey (see ClassWAP.compute_derivs_cosmo) so permute
        # with it - else a tracer's biases get differentiated on another tracer's ln(d) grid
        cf.lnd_survey = [cosmo_funcs.lnd_survey[i] for i in idx]
        cf.beta_cosmo = [cosmo_funcs.beta_cosmo[i] for i in idx]
        return cf

    def setup_multitracer(self, cosmo_funcs: ClassWAP | None = None) -> list[list[ClassWAP]]:
        """So lets set up cosmo_funcs objects for each multi-tracer combination and store in a list.
        If multi-tracer:
        | XX XY |
        | YX YY |
        Could be 3x3 matrix if we define 3 tracers...
        we also need to define for bispectrum even with two tracers
        """
        if cosmo_funcs is None:
            cosmo_funcs = self.cosmo_funcs  # use the cosmo_funcs of the forecast object

        if cosmo_funcs.multi_tracer:
            cf_mat = []
            for i in range(cosmo_funcs.N_tracers):
                cf_row = []
                for j in range(cosmo_funcs.N_tracers):
                    cf = self._tracer_view(cosmo_funcs, (i, j))
                    # cf.survey_params = [cosmo_funcs.survey_params[i], cosmo_funcs.survey_params[j]]
                    if i == j:  # then auto-correlation
                        cf.multi_tracer = False  # now single tracer
                        cf.n_g = cf.survey[0].n_g

                    cf_row.append(cf)
                cf_mat.append(cf_row)

            return cf_mat

        return [[cosmo_funcs]]

    def setup_multitracer_bk(self, cosmo_funcs: ClassWAP | None = None) -> list[list[list[ClassWAP]]]:
        """Now for bisepctrum
        If multi-tracer: 2 x 2 x 2 shape
        Could be 3x3x3 matrix if we define 3 tracers...
        """
        if cosmo_funcs is None:
            cosmo_funcs = self.cosmo_funcs  # use the cosmo_funcs of the forecast object

        if cosmo_funcs.multi_tracer:
            cf_matrix = []
            N = cosmo_funcs.N_tracers
            for i in range(N):
                cf_mat = []  # 2D slice
                for j in range(N):
                    cf_row = []
                    for k in range(N):
                        # Map the three tracers
                        cf = self._tracer_view(cosmo_funcs, (i, j, k))
                        # cf.survey_params = [cosmo_funcs.survey_params[i],cosmo_funcs.survey_params[j],cosmo_funcs.survey_params[k]]

                        # Logic for auto-correlation (when all three are the same)
                        if i == j == k:
                            cf.multi_tracer = False
                            cf.n_g = cf.survey[0].n_g
                        else:
                            cf.multi_tracer = True

                        cf_row.append(cf)
                    cf_mat.append(cf_row)
                cf_matrix.append(cf_mat)

            return cf_matrix

        return [[[cosmo_funcs]]]

    def attach_fiducial_survey(self, cf_h: ClassWAP) -> ClassWAP:
        """Complete a shifted-cosmology object for the cosmology derivatives: attach the
        fiducial survey (biases held fixed - see ClassWAP.adopt_survey) and pre-build its
        tracer-combination views, mirroring self.cf_mat/cf_mat_bk. five_point_stencil picks
        the view matching the data-vector row it is differentiating."""
        cf_h.adopt_survey(self.cosmo_funcs)
        if cf_h.multi_tracer:
            cf_h.cf_mat = self.setup_multitracer(cf_h)
            cf_h.cf_mat_bk = self.setup_multitracer_bk(cf_h)
        return cf_h

    ######################################################### helper functions - just simplify calls slightly

    def get_pk_bin(
        self, i: int = 0, all_tracer: bool = False, cache: list[dict] | None = None, cov_terms: str | None = None
    ) -> PkForecast:
        """Get PkForecast object for a single redshift bin"""
        return PkForecast(
            self.z_bins[i],
            self.cosmo_funcs,
            self,
            k_max=self.k_max_list[i],
            all_tracer=all_tracer,
            cache=cache,
            cov_terms=cov_terms,
        )

    def get_bk_bin(
        self, i: int = 0, all_tracer: bool = False, cache: list[dict] | None = None, cov_terms: str | None = None
    ) -> BkForecast:
        """Get BkForecast object for a single redshift bin"""
        return BkForecast(
            self.z_bins[i],
            self.cosmo_funcs,
            self,
            k_max=self.bk_max_list[i],
            all_tracer=all_tracer,
            cache=cache,
            cov_terms=cov_terms,
        )

    ############################################################### simple SNR forecasts
    def pk_SNR(
        self,
        term: str,
        pkln: str,
        param: str | list[str] | None = None,
        param2: str | None = None,
        t: float | None = None,
        verbose: bool = True,
        sigma: float | None = None,
        cov_terms: str | None = None,
        all_tracer: bool = False,
        kernels: str | list[str] | None = None,
        mu_grid: list | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """
        Get SNR at several redshifts for a given survey and contribution - power spectrum
        """
        # get SNRs for each redshift bin
        snr = np.zeros((len(self.k_max_list)), dtype=np.complex64)
        for i in tqdm(range(len(self.k_max_list))) if verbose else range(len(self.k_max_list)):
            foreclass = self.get_pk_bin(i, all_tracer=all_tracer, cov_terms=cov_terms)
            snr[i] = foreclass.SNR(
                term, ln=pkln, param=param, param2=param2, t=t, sigma=sigma, kernels=kernels, mu_grid=mu_grid, **kwargs
            )
        return snr

    def bk_SNR(
        self,
        term: str,
        bkln: str,
        param: str | list[str] | None = None,
        param2: str | None = None,
        m: int = 0,
        r: int = 0,
        s: int = 0,
        verbose: bool = True,
        sigma: float | None = None,
        cov_terms: str | None = None,
        all_tracer: bool = False,
        bk_kernels: str | list[str] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """
        Get SNR at several redshifts for a given survey and contribution - bispectrum
        """
        # get SNRs for each redshift bin
        snr = np.zeros((len(self.bk_max_list)), dtype=np.complex64)
        for i in tqdm(range(len(self.bk_max_list))) if verbose else range(len(self.bk_max_list)):
            foreclass = self.get_bk_bin(i, all_tracer=all_tracer, cov_terms=cov_terms)
            snr[i] = foreclass.SNR(
                term, ln=bkln, param=param, param2=param2, m=m, r=r, s=s, sigma=sigma, kernels=bk_kernels, **kwargs
            )
        return snr

    def combined_SNR(
        self,
        term: str,
        pkln: str,
        bkln: str,
        param: str | list[str] | None = None,
        param2: str | None = None,
        m: int = 0,
        t: float | None = None,
        r: int = 0,
        s: int = 0,
        verbose: bool = True,
        sigma: float | None = None,
        cov_terms: str | None = None,
        all_tracer: bool = False,
        kernels: str | list[str] | None = None,
        mu_grid: list | None = None,
        bk_kernels: str | list[str] | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """
        Get SNR at several redshifts for a given survey and contribution - powerspectrum + bispectrum
        """
        # get SNRs for each redshift bin
        snr = np.zeros((len(self.k_max_list)), dtype=np.complex64)
        for i in range(len(self.k_max_list)):
            foreclass = Forecast(
                self.z_bins[i],
                self.cosmo_funcs,
                self,
                k_max=self.k_max_list[i],
                all_tracer=all_tracer,
                cov_terms=cov_terms,
            )
            snr[i] = foreclass.combined(
                term,
                pkln=pkln,
                bkln=bkln,
                param=param,
                param2=param2,
                m=m,
                t=t,
                r=r,
                s=s,
                sigma=sigma,
                kernels=kernels,
                mu_grid=mu_grid,
                bk_kernels=bk_kernels,
                bk_max=self.bk_max_list[i],
                **kwargs,
            )
        return snr

    ######################################################## Routines for fishers and MCMC

    @staticmethod
    def stencil_offsets(order: int) -> list[int]:
        """Sample offsets (in units of h) for central finite-diff derivative - canonical order.
        order=5: five-point stencil (4 evals). order=3: central difference (2 evals, ~2x faster)."""
        if order == 3:
            return [1, -1]
        if order == 5:
            return [2, 1, -1, -2]
        raise ValueError(f"stencil must be 3 or 5, got {order}")

    def _precompute_cache(self, param_list: list[str], dh: float = 1e-3) -> list[dict[str, Any]] | None:
        """
        Pre-computes the cosmo_funcs objects needed for the stencil (4 for five-point, 2 for three-point) - is less necessary now cosmo_funcs has been sped up x50
        for each cosmological parameter. This is done only once for the entire forecast instead of for each bin.
        """

        offsets = self.stencil_offsets(self.stencil)  # 4 points for 5-point, 2 for 3-point
        cache = [{} for _ in range(len(offsets) + 1)]  # last entry stores the step h

        cosmo_params = [p for p in param_list if p in utils.COSMO_PARAMS]
        if cosmo_params:
            for param in cosmo_params:
                current_value = getattr(self.cosmo_funcs, param)
                h = dh * current_value if current_value != 0 else dh  # fallback for zero fiducial (e.g. wa)
                cache[-1][param] = h

                K_MAX = self.cosmo_funcs.K_MAX
                if K_MAX > 1:  # biases are held fixed for cosmology derivatives so high-k Pk is never needed
                    K_MAX = 1

                nonlin = self.cosmo_funcs.nonlin  # Pk_NL is only ever read when nonlin=True
                fid_kwargs = utils.fiducial_cosmo_kwargs(self.cosmo_funcs)  # every other param held at fiducial
                for i, n in enumerate(offsets):
                    cosmo_kwargs = {**fid_kwargs, param: current_value + n * h}
                    if self.cosmo_funcs.emulator:
                        cosmo_h, params = utils.get_cosmo(**cosmo_kwargs, emulator=self.cosmo_funcs.emulator)
                        kwargs = {"emulator": self.cosmo_funcs.emu, "params": params}
                    else:
                        cosmo_h = utils.get_cosmo(
                            **cosmo_kwargs,
                            k_max=K_MAX * self.cosmo_funcs.h,
                            method_nl="halofit" if nonlin else None,  # skip halofit when unused
                        )
                        kwargs = {}
                    # biases are held fixed at fiducial for cosmology derivatives (partial derivatives)
                    cache[i][param] = self.attach_fiducial_survey(
                        cw.ClassWAP(cosmo_h, fast=True, nonlin=nonlin, **kwargs)
                    )

                    cosmo_h.struct_cleanup()
                    cosmo_h.empty()

        if not cache[0]:  # empty
            return None
        return cache

    def _precompute_derivatives_and_covariances(
        self,
        param_list: list[str],
        terms: str = "NPP",
        cov_terms: str | None = None,
        pkln: str | None = None,
        bkln: str | None = None,
        t: float | None = None,
        r: int = 0,
        s: int = 0,
        sigma: float | None = None,
        verbose: bool = True,
        all_tracer: bool = False,
        use_cache: bool = True,
        compute_cov: bool = True,
        bk_terms: str | None = None,
        bk_param_list: list | None = None,
        pinv_rtol: float | None = 1e-10,
        kernels: str | list[str] | None = None,
        mu_grid: list | None = None,
        bk_kernels: str | list[str] | None = None,
        bk_mu_grid: list | None = None,
        bin_done: Callable[[int, list, list], None] | None = None,
        **kwargs: Any,
    ) -> tuple[list[list[dict[str, np.ndarray]]], list[dict[str, np.ndarray]]]:
        """
        Precompute all values for fisher matrix - computes covariance and data vector for each parameter once for each bin.
        Also used by Sampler to build the fixed true-theory data vector and inverse covariances.

        bk_terms: contribution selector for the bispectrum data vector (defaults to terms).
        bk_param_list: per-index parameter for bk derivatives; defaults to param_list. Lets the bk
            side differentiate w.r.t. different terms than pk (e.g. different bias_list per probe).
        bk_kernels: numeric-mu kernels summed onto bk_terms - see get_fish.
        bk_mu_grid: [n_mu, n_phi] for bk_kernels - see get_fish.
        bin_done: called as bin_done(i, data_vector, inv_covs) once bin i is complete, after which its non-Gaussian
            (WoodburyInvCov) inverses are dropped - ~0.5 GB a bin for a multi-tracer P+B with cov_ng, which held
            for every bin is most of a forecast's memory. For the Fisher, which needs each bin once; the Sampler
            keeps them all.
        """
        num_params = len(param_list)
        num_bins = len(self.z_bins)
        if bk_param_list is None:
            bk_param_list = param_list

        validate_kernel_amplitudes(
            param_list + bk_param_list,
            [kernels if pkln else None, bk_kernels if bkln else None],
            self.cosmo_funcs.term_list,
        )

        if use_cache:
            cache = self._precompute_cache(param_list)
        else:
            cache = None

        # Caching structures
        # derivs[param_idx][bin_idx] = {'pk': pk_deriv, 'bk': bk_deriv}
        data_vector = [[{} for _ in range(num_bins)] for _ in range(num_params)]
        inv_covs = [{} for _ in range(num_bins)]

        joint = bool(pkln and bkln and self.cov_ng)  # the pk-bk cross-covariance couples them

        if verbose:
            logger.info("Step 1: Pre-computing derivatives and inverse covariances...")
        for i in tqdm(range(num_bins), disable=not verbose, desc="Bin Loop"):
            # --- Covariance Calculation (once per bin) --- using cached derivatives and inverse covariances
            if pkln:
                pk_fc = self.get_pk_bin(i, all_tracer=all_tracer, cache=cache, cov_terms=cov_terms)
                if compute_cov and not joint:
                    pk_cov_mat = pk_fc.get_cov_mat(pkln, sigma=sigma, n_mu=self.n_mu)
                    inv_covs[i]["pk"] = pk_fc.invert_matrix(pk_cov_mat, pinv_rtol)

            if bkln:
                bk_fc = self.get_bk_bin(i, all_tracer=all_tracer, cache=cache, cov_terms=cov_terms)
                if compute_cov and not joint:
                    inv_covs[i]["bk"] = bk_fc.get_inv_cov(
                        bkln, sigma=sigma, pinv_rtol=pinv_rtol, n_mu=self.n_mu, n_phi=self.n_phi
                    )

            if compute_cov and joint:
                inv_covs[i]["pkbk"] = joint_inv_cov(
                    pk_fc,
                    bk_fc,
                    pkln,
                    bkln,
                    sigma=sigma,
                    pinv_rtol=pinv_rtol,
                    n_mu_pk=self.n_mu,
                    n_mu=self.n_mu,
                    n_phi=self.n_phi,
                )

            # --- Get data vector (once per parameter per bin) Pk and Bk
            pk_kernel_cache, bk_kernel_cache = {}, {}
            for j, param in enumerate(param_list):
                if pkln:
                    pk_deriv = pk_fc.get_data_vector(
                        terms,
                        pkln,
                        param=param,
                        t=t,
                        sigma=sigma,
                        kernels=kernels,
                        mu_grid=mu_grid,
                        _kernel_cache=pk_kernel_cache,
                        **kwargs,
                    )
                    data_vector[j][i]["pk"] = pk_deriv
                if bkln:
                    bk_deriv = bk_fc.get_data_vector(
                        bk_terms,
                        bkln,
                        param=bk_param_list[j],
                        r=r,
                        s=s,
                        sigma=sigma,
                        kernels=bk_kernels,
                        mu_grid=bk_mu_grid,
                        _kernel_cache=bk_kernel_cache,
                        **kwargs,
                    )
                    data_vector[j][i]["bk"] = bk_deriv

            if bin_done is not None:
                bin_done(i, data_vector, inv_covs)
                inv_covs[i] = {key: v for key, v in inv_covs[i].items() if not isinstance(v, WoodburyInvCov)}

        return data_vector, inv_covs

    def _fisher_element(
        self,
        derivs: list[list[dict[str, np.ndarray]]],
        inv_covs: list[dict[str, np.ndarray]],
        i: int,
        j: int,
        bin_idx: int,
        pkln: str | None,
        bkln: str | None,
    ) -> float:
        """Single-bin Fisher contribution between params i and j (indices into all_param_list).
        Uses cached derivatives and inverse covariances."""
        if "pkbk" in inv_covs[bin_idx]:  # joint - the pk-bk cross-covariance couples them
            d1 = (derivs[i][bin_idx]["pk"], derivs[i][bin_idx]["bk"])
            d2 = (derivs[j][bin_idx]["pk"], derivs[j][bin_idx]["bk"])
            return contract(d1, inv_covs[bin_idx]["pkbk"], d2).real

        val = 0.0
        if pkln:
            d1 = derivs[i][bin_idx]["pk"]
            d2 = derivs[j][bin_idx]["pk"]
            inv_cov = inv_covs[bin_idx]["pk"]
            val += contract(d1, inv_cov, d2).real
        if bkln:
            d1 = derivs[i][bin_idx]["bk"]
            d2 = derivs[j][bin_idx]["bk"]
            inv_cov = inv_covs[bin_idx]["bk"]
            val += contract(d1, inv_cov, d2).real
        return val

    def _fisher_block(
        self,
        derivs: list[list[dict[str, np.ndarray]]],
        inv_covs: list[dict[str, np.ndarray]],
        bin_idx: int,
        rows: range,
        cols: range,
        pkln: str | None,
        bkln: str | None,
    ) -> np.ndarray:
        """Single-bin Fisher elements between params rows and cols (index ranges into all_param_list) - a diagonal
        block (rows == cols) computes each pair once and uses symmetry for the rest."""
        out = np.zeros((len(rows), len(cols)))
        for a, i in enumerate(rows):
            for b, j in enumerate(cols):
                if rows == cols and b < a:
                    out[a, b] = out[b, a]
                else:
                    out[a, b] = self._fisher_element(derivs, inv_covs, i, j, bin_idx, pkln, bkln)
        return out

    def set_selection_basis(self, params: list) -> bool:
        """(n_evol, Q) or (b_e, Q) for the selection functions - (b_e, Q) whenever a 'be' param (per bin or an
        amplitude, e.g. 'Xbe', 'A_be') is given, which makes 'Q' Q at fixed b_e (see utils.selection_key).
        Mixing 'be' and 'n_evol' would put b_e in twice, so that is an error."""
        names = [p for p in params if isinstance(p, str)]
        bases = {p[1:] if p[:1] in ("X", "Y") else p for p in names}
        bases |= {p[2:] for p in names if p in self.amp_bias}
        if {"n_evol", "be"} <= bases:
            raise ValueError("Both 'be' and 'n_evol' given - use one of the (be, Q) or (n_evol, Q) bases.")
        self.be_basis = "be" in bases
        return self.be_basis

    def _per_bin_params(self, per_bin_params: str | list[str] | None, param_list: list) -> list[str]:
        """per_bin_params as a list, each checked - and the selection basis it and param_list set (get_fish and
        get_cumulative_fish)"""
        if per_bin_params is None:
            per_bin_params = []
        elif not isinstance(per_bin_params, list):
            per_bin_params = [per_bin_params]

        # add warning for biases allowed in this path
        for p in per_bin_params:
            # a spectrum amplitude in each bin - a kernel or analytic term, or a composite of them, e.g. ['LP', 'WAGR',
            # 'RRGR']. Its derivative is the same per bin as for a global amplitude, only kept in that bin's block
            if all(name in KERNEL_NAMES or name in self.cosmo_funcs.term_list for name in as_list(p)):
                continue
            base = p[1:] if p[:1] in ("X", "Y") else p
            if p != "delta_b" and base not in self.biases + self.linked_bias:
                raise NotImplementedError(f"per_bin_params entry '{p}' is not a supported per-bin bias.")
        self.set_selection_basis(per_bin_params + param_list)
        return per_bin_params

    def _rename_composite_params(self, param_list: list[str | list[str]]) -> list[str]:
        """so if one "param" is a list itself - then lets just call our parameter in some frankenstein way"""
        param_list_names = []
        for param in param_list:
            if isinstance(param, list):
                param = "_".join(param)
            param_list_names.append(param)
        return param_list_names

    def build_bias_prior(
        self,
        per_bin_params: list[str],
        bias_prior: bool | object | list = True,
        bins: np.ndarray | list[int] | None = None,
        **prior_kwargs: Any,
    ) -> np.ndarray:
        """Gaussian prior Fisher on the per-bin n_evol (or b_e) and Q - forward-modelled LF errors by default.

        Builds (or uses) a LFBiasPrior, evaluates the joint covariance of its
        selection-function components at the bin centres (self.z_mid) and returns the
        inverse (prior Fisher) scattered into the matching slots of per_bin_params - shape
        (N*N_B, N*N_B) over the N bins, bin by bin as the full Fisher's per-bin block. Block diagonal
        unless the prior couples redshifts (LFBiasPrior, GPBiasPrior). per_bin params with no
        matching component (e.g. b_1) get a zero prior.

        Components are 'n_evol'/'be'/'Q' for a single tracer, or the per-tracer 'Xn_evol','Xbe','XQ',...
        for a bright/faint split (X = bright = tracer 0, Y = faint = tracer 1); the
        bright-faint correlation through the shared luminosity function is captured in the
        joint covariance.

        bias_prior: True to build from the survey's luminosity function, or a pre-built
            LFBiasPrior/SelectionPrior/GPBiasPrior instance - or a list of them, whose prior Fishers add.
            prior_kwargs are forwarded to LFBiasPrior.
        bins: the bins to build it for (default all) - the prior's marginal on them, i.e. the inverse of its
            covariance restricted to those bins, not the restriction of the full prior Fisher. For a list, add
            the prior Fishers over all bins before marginalising.
        """
        prior = lf_priors.bias_precision(
            bias_prior, per_bin_params, self.z_mid, self.cosmo_funcs.survey_params, **prior_kwargs
        )
        return prior if bins is None else self._marginal_prior(prior, bins)

    build_lf_prior = build_bias_prior  # old spelling

    def _marginal_prior(self, prior: np.ndarray, bins: np.ndarray | list[int]) -> np.ndarray:
        """Marginalise the combined prior Fisher over the bins left out, keeping the requested bin order."""
        slots = np.arange(len(prior)).reshape(self.N_bins, -1)
        keep = slots[bins].ravel()
        # Only marginalise parameters with a prior - b_1 etc. would give a singular block.
        drop = np.setdiff1d(np.flatnonzero(np.diag(prior)), keep)
        marginal = prior[np.ix_(keep, keep)]
        cross = prior[np.ix_(keep, drop)]
        if np.any(cross):
            marginal -= cross @ solve(prior[np.ix_(drop, drop)], cross.T, assume_a="pos")
        return marginal

    def build_ssc_prior(self, per_bin_params: list[str]) -> np.ndarray:
        """Per-bin prior Fisher 1/sigma_b^2 on 'delta_b', the bin's super-sample mode (see core.Forecast.sigma_b2) -
        marginalising it adds sigma_b^2 r r^dagger to the covariance, r = dd/d delta_b. Shape (N_bins, N_B, N_B)"""
        i = per_bin_params.index("delta_b")
        prior = np.zeros((self.N_bins, len(per_bin_params), len(per_bin_params)))
        for k in range(self.N_bins):
            prior[k, i, i] = 1 / self.get_pk_bin(k).sigma_b2()
        return prior

    def _per_bin_prior(self, per_bin_params: list[str], bias_prior: bool | object | list) -> np.ndarray | None:
        """Full prior Fisher on the per-bin block, with the selection and delta_b priors added once.
        None without per-bin params"""
        if not per_bin_params:
            if bias_prior is not False:
                raise ValueError("bias_prior needs matching per_bin_params.")
            return None
        if bias_prior is False:
            prior = np.zeros((self.N_bins * len(per_bin_params),) * 2)
        else:
            prior = self.build_bias_prior(per_bin_params, bias_prior)
        if "delta_b" in per_bin_params:
            prior += block_diag(*self.build_ssc_prior(per_bin_params))
        return prior

    @staticmethod
    def _join_per_bin_blocks(F_AB, F_BB, prior):
        """Every bin's per-bin block as one, with the prior."""
        return np.concatenate(F_AB, axis=1), block_diag(*F_BB) + prior

    @staticmethod
    def _schur(F_AA, F_AB, F_BB, precondition):
        # Schur complement over the whole per-bin block: F_marg = F_AA - F_AB @ inv(F_BB) @ F_AB.T
        # and likewise B_marg = B_A - F_AB @ inv(F_BB) @ B_B. F_BB is block diagonal - each bin on its own,
        # i.e. a sum over bins - unless a prior couples them
        cov = utils.solve_preconditioned(F_BB, precondition)
        weights = F_AB @ cov
        return F_AA - weights @ F_AB.T, cov, weights

    def get_fish(
        self,
        param_list: str | list[str],
        kernels: str | list[str] | None = None,
        cov_terms: str | None = None,
        pkln: str | None = None,
        bkln: str | None = None,
        m: int = 0,
        all_tracer: bool = False,
        verbose: bool = True,
        sigma: float | None = None,
        bias_list: str | list[str] | None = None,
        bk_bias_list: str | list[str] | None = None,
        use_cache: bool = True,
        bk_kernels: str | list[str] | None = None,
        per_bin_params: str | list[str] | None = None,
        marginalize_per_bin: bool = True,
        precondition: bool = True,
        pinv_rtol: float | None = 1e-10,
        stencil: int = 5,
        mu_grid: list | None = None,
        bk_mu_grid: list | None = None,
        bias_prior: bool | object | list = False,
        terms: str | list[str] | None = None,
        bk_terms: str | list[str] | None = None,
        t: float | None = None,
        r: int = 0,
        s: int = 0,
        **kwargs: Any,
    ) -> FisherMat:
        """
        Compute fisher minimising redundancy (only compute each data vector/covariance one for each bin (and parameter of relevant).
        This routine computes covariance and data vector for each parameter once for each bin, then assembles the Fisher matrix.
        Also allows for computation of best fit bias using bias terms which can be a list. - this is also the most efficient way to do this!

        per_bin_params: For per bin redshift dependent parameters e.g. b_1, Q etc. Also takes the linked
            biases 'b_phi' (= survey.loc.b_01) and 'b_phi_e', which raises b_phi additively and b_e by
            f(z)/2 of that - both fiducially b_phi(z_mid), globally 'A_b_phi_e'. Note b_phi only ever
            enters multiplied by fNL, so at fNL=0 'b_phi' does nothing and 'b_phi_e' is a pure b_e shift.
            'delta_b' is the bin's super-sample mode, with its prior 1/sigma_b^2 added - see build_ssc_prior.
            With marginalize_per_bin=True (default) the per-bin block
            is marginalised out via a Schur complement and the returned FisherMat covers
            only the global params (per-bin parameter covariances available via per_bin_cov).
            With marginalize_per_bin=False the full block matrix is returned with expanded
            names like "b_1[n]". for the nth bin

        bias_prior: add a prior on the per-bin selection functions n_evol (or b_e) and Q (see
            cosmo_wap.lib.lf_priors), injected into the per-bin blocks before
            marginalisation. Requires the matching per_bin_params ('n_evol'/'Q' or 'be'/'Q' single tracer,
            'XQ'/'YQ' etc. for a bright/faint split). Pass True to forward-model it from the luminosity-function
            fit errors, or a pre-built LFBiasPrior/SelectionPrior instance - or a GPBiasPrior. LFBiasPrior and
            GPBiasPrior couple the bins. A list of them adds their prior Fishers, e.g. [True, GPBiasPrior(...)].

        stencil: finite-diff order for parameter derivatives. 5 (default) is the five-point
            stencil; 3 is a central difference (2 evals instead of 4, ~2x faster, lower accuracy).

        Cosmology derivatives are partial derivatives at fixed bias: the survey bias
            functions are held at their fiducial values (see ClassWAP.adopt_survey) - biases
            are nuisance parameters marginalised separately. The MCMC sampler does the same
            by default; refit_HOD=True refits the HOD at each sampled cosmology.

        kernels: the signal (default ['N']). Kernel names
            ('N','LP','I', the PNG shapes 'Loc'/'Eq'/'Orth' or all three as 'PNG', and the finer
            'L'/'TD'/'ISW'/'kappa_g') are computed via the fast
            numeric-mu path (one P(k,mu) per tracer combo, projected to each multipole), so e.g.
            kernels=['N','LP','I'] replaces the analytic NPP/GR/IntInt/IntNPP terms. Also sets the
            bispectrum's - see bk_kernels. [] for none, i.e. an analytic signal from terms alone.
        terms: analytic contributions summed onto the kernels, on the per-multipole path - mainly the
            wide-separation ones the kernels don't have, e.g. 'WSGR'. One duplicating an active
            kernel (NPP with 'N', GR1/GR2 with 'LP', ...) raises - see amplitudes.TERM_KERNELS.
            bk_terms defaults to terms.
        mu_grid: [n_mu, GL, los_n, deg] controlling the numeric-mu grid, with an optional
            5th entry n_p (the p-grid the LOS basis is splined on - see get_int_K1).
            Defaults (mu_grid=None, or a None entry) to the get_multipoles values:
            n_mu=48, GL=True, los_n=8, deg=8, n_p=2000. GL=True is the composite
            Gauss-Legendre grid (see get_mu_grid); GL=False falls back to the trapezoid
            grid, which needs n_mu of a few hundred to match it. The sampler defaults
            n_p to 1000 instead - see Sampler.__init__.
        bk_kernels: the same for the bispectrum, summed onto bk_terms, e.g. ['N','LP'] replaces NPP/GR1/GR2.
            Defaults to the local ones of kernels. B(mu,phi) is computed once per tracer combo and projected to each
            multipole. [] for none, e.g. to use the analytic bispectrum through bk_terms.
            Integrated kernels ('I', 'L', ...) only when named here, with the local ones - they take minutes. Only
            their own amplitude, e.g. bias_list='I', sees them: every other derivative is of the local kernels. 'I' is
            incomplete - the second order part is lensing only, and radial_window has no bispectrum yet. See
            bk.combined.bk_kernel_multipoles.
        bk_mu_grid: [n_mu, n_phi], the (mu, phi) grid for bk_kernels. Defaults (None, or a None entry) to
            numeric_mu.bk.get_multipoles' 16 x 16. Local kernels without FoG are exact at 8 x 8, which
            the sampler defaults to instead - see Sampler.__init__.

        Kernel names in param_list (e.g. 'LP', 'I') are spectrum amplitudes, fiducially 1.
            Their derivative is the numerical signal with all configured kernels minus the signal
            without that kernel. A nested list, e.g. [['LP', 'I']], sums those derivatives for one
            shared amplitude (LP_I); shared cross terms enter each template. Active kernel names
            take precedence over analytic terms with the same name. A kernel absent from a probe
            contributes zero there; kernels still need the implementation required by that probe.
        """
        bias_prior = lf_priors.resolve_bias_prior(bias_prior, kwargs)
        # the set-up as called, so FisherMat.compute_biases reruns exactly this - first, before any argument is rebound.
        # Not the bias lists, nor bias_prior: it only adds to the per-bin blocks, which the conditional bias holds fixed
        # (and a prior object need not pickle with the config)
        fish_args = {
            name: value
            for name, value in locals().items()
            if name not in ("self", "bias_list", "bk_bias_list", "verbose", "bias_prior", "kwargs")
        } | kwargs

        self.stencil = stencil  # read by _precompute_cache and five_point_stencil

        if not isinstance(param_list, list):  # if item is not a list, make it one
            param_list = [param_list]

        per_bin_params = self._per_bin_params(per_bin_params, param_list)

        kernels, bk_kernels, terms, bk_terms = resolve_signal(kernels, bk_kernels, terms, bk_terms, pkln, bkln)

        param_list_names = self._rename_composite_params(
            param_list
        )  # get combined names for list of params - is used here to save biases
        per_bin_names = self._rename_composite_params(per_bin_params)

        N_A = len(param_list)  # global parameters
        N_B = len(per_bin_params)  # per bin parameters
        N_bins = len(self.z_bins)

        if bias_list:
            if not isinstance(bias_list, list):  # if item is not a list, make it one
                bias_list = [bias_list]

            if bk_bias_list is not None:
                # collapse both sides to a single composite - one bfb output combining pk + bk
                if not isinstance(bk_bias_list, list):
                    bk_bias_list = [bk_bias_list]
                bias_list = [bias_list]
                bk_bias_list = [bk_bias_list]

            # Order: [globals, per-bin, biases] so existing bias indexing logic stays simple
            all_param_list = param_list + per_bin_params + bias_list
            bk_all_param_list = param_list + per_bin_params + (bk_bias_list if bk_bias_list is not None else bias_list)

            N_b = len(bias_list)
        else:
            all_param_list = param_list + per_bin_params
            bk_all_param_list = all_param_list

        # Block accumulators (per-bin params live in indices [N_A : N_A+N_B] of all_param_list)
        F_AA = np.zeros((N_A, N_A))
        # fishers per bin
        F_AB = np.zeros((N_bins, N_A, N_B)) if N_B else None
        F_BB = np.zeros((N_bins, N_B, N_B)) if N_B else None

        # Bias vectors B_i = dD/dθ_i^† C^-1 ΔD for each neglected term: B_A over the global params,
        # B_B per bin over the per-bin params. FisherMat turns these into the marginalised shift F^-1 B.
        B_A, B_B = None, None
        if bias_list:
            bias_offset = N_A + N_B  # bias entries start here in all_param_list
            B_A = np.zeros((N_b, N_A))
            B_B = np.zeros((N_b, N_bins, N_B))

        def assemble_bin(k: int, derivs: list, inv_covs: list) -> None:
            """Bin k's Fisher and bias blocks, as soon as the bin is precomputed - so its non-Gaussian inverse
            covariance can be dropped (see _precompute_derivatives_and_covariances)"""

            i_A, i_B = range(N_A), range(N_A, N_A + N_B)  # global and per-bin params in all_param_list

            # global-global (sum over all bins)
            F_AA[:] += self._fisher_block(derivs, inv_covs, k, i_A, i_A, pkln, bkln)

            # cross global x per-bin, and per-bin self (only bin k contributes to bin k's block)
            if N_B:
                F_AB[k] = self._fisher_block(derivs, inv_covs, k, i_A, i_B, pkln, bkln)
                F_BB[k] = self._fisher_block(derivs, inv_covs, k, i_B, i_B, pkln, bkln)

            if bias_list:
                i_b = range(bias_offset, bias_offset + N_b)
                B_A[:] += self._fisher_block(derivs, inv_covs, k, i_A, i_b, pkln, bkln).T
                B_B[:, k] = self._fisher_block(derivs, inv_covs, k, i_B, i_b, pkln, bkln).T

        # Forward-modelled luminosity-function prior on the per-bin b_e/Q blocks - built before the precompute, so a
        # bad bias_prior fails fast. The per-bin b_e/Q derivative is additive in absolute bias units (see core.py),
        # so the prior covariance from the MC push-forward adds straight onto F_BB - the whole per-bin block,
        # ordered bin by bin, since LFBiasPrior and GPBiasPrior couple bins.
        prior = self._per_bin_prior(per_bin_params, bias_prior)

        # Precompute - each bin assembled as it is done
        derivs, inv_covs = self._precompute_derivatives_and_covariances(
            all_param_list,
            terms,
            cov_terms,
            pkln,
            bkln,
            t,
            r,
            s,
            sigma=sigma,
            verbose=verbose,
            all_tracer=all_tracer,
            use_cache=use_cache,
            bk_terms=bk_terms,
            bk_param_list=bk_all_param_list,
            pinv_rtol=pinv_rtol,
            kernels=kernels,
            mu_grid=mu_grid,
            bk_kernels=bk_kernels,
            bk_mu_grid=bk_mu_grid,
            bin_done=assemble_bin,
            **kwargs,
        )

        # lets save them - inv_covs without the non-Gaussian inverses, dropped bin by bin
        self.derivs = derivs
        self.inv_covs = inv_covs

        # conditional shift B_i/F_ii (all other params and per-bin nuisance fixed) - Addis et al. 2025 convention
        bias = [dict(zip(param_list_names, B / np.diag(F_AA))) for B in B_A] if bias_list else None

        # store stuff for use in FishMat
        config = {"terms": terms, "pkln": pkln, "bkln": bkln, "t": t, "r": r, "s": s, "sigma": sigma, "bias": bias}
        config.update(kernels=kernels, bk_kernels=bk_kernels, bk_terms=bk_terms, mu_grid=mu_grid, bk_mu_grid=bk_mu_grid)
        config["fish_args"] = fish_args

        if N_B == 0:
            config["B"] = B_A
            return FisherMat(
                F_AA, self, param_list, config=config, precondition=precondition
            )  # without any per-bin params, just return the global parameter block

        F_AB_full, F_BB_full = self._join_per_bin_blocks(F_AB, F_BB, prior)
        if marginalize_per_bin:
            F_marg, Fbb_inv, weights = self._schur(F_AA, F_AB_full, F_BB_full, precondition)
            per_bin_cov = np.einsum("kikj->kij", Fbb_inv.reshape(N_bins, N_B, N_bins, N_B))  # each bin's own block
            config["B"] = None if B_A is None else B_A - (weights @ B_B.reshape(N_b, -1).T).T
            return FisherMat(
                F_marg,
                self,
                param_list,
                config=config,
                per_bin_cov=per_bin_cov,
                per_bin_param_list=per_bin_names,
                precondition=precondition,
            )

        # Full block matrix: [globals, per_bin_bin0, per_bin_bin1, ...]
        # Build it!
        F_full = np.block([[F_AA, F_AB_full], [F_AB_full.T, F_BB_full]])
        if B_A is not None:  # same ordering as F_full: globals, then per-bin params bin by bin
            config["B"] = np.concatenate([B_A, B_B.reshape(N_b, N_bins * N_B)], axis=1)
        # sure we could have some better naming convention
        expanded_names = list(param_list) + [f"{name}[{k}]" for k in range(N_bins) for name in per_bin_names]
        return FisherMat(
            F_full,
            self,
            expanded_names,
            config=config,
            per_bin_param_list=per_bin_names,
            precondition=precondition,
        )

    def get_cumulative_fish(
        self,
        param_list: str | list[str],
        per_bin_params: str | list[str] | None = None,
        kernels: str | list[str] | None = None,
        cov_terms: str | None = None,
        pkln: str | None = None,
        bkln: str | None = None,
        all_tracer: bool = False,
        verbose: bool = True,
        sigma: float | None = None,
        bk_kernels: str | list[str] | None = None,
        precondition: bool = True,
        pinv_rtol: float | None = 1e-10,
        use_cache: bool = True,
        cumulative: bool = True,
        bias_prior: bool | object | list = False,
        terms: str | list[str] | None = None,
        bk_terms: str | list[str] | None = None,
        t: float | None = None,
        r: int = 0,
        s: int = 0,
        **kwargs: Any,
    ) -> list[FisherMat]:
        """Per-bin marginalised Fisher on global param(s), optionally accumulated over redshift bins.

        Returns one FisherMat per redshift bin (in stored order, i.e. ascending redshift),
        with per_bin_params marginalised out within each bin.

        - cumulative=True (default): entry k uses bins 0..k. The final entry is identical to
          get_fish(..., marginalize_per_bin=True).
        - cumulative=False: entry k uses bin k alone (each redshift bin in isolation).

        Without a prior coupling bins the Schur-marginalised Fisher is additive over bins:
            G_k     = F_AA_k - F_AB_k @ inv(F_BB_k) @ F_AB_k.T
            F_cum_K = sum_{k<=K} G_k
        LFBiasPrior and GPBiasPrior couple them, so each entry instead marginalises the per-bin block of its bins
        jointly, under the prior's marginal on those bins (see build_bias_prior) - which is the sum above when nothing
        couples them.

        param_list: global parameter(s) shared across bins (e.g. "fNL").
        per_bin_params: nuisance parameters that take an independent value per bin and are
            marginalised over within each bin (e.g. bias parameters).
        bias_prior: add a prior on the per-bin n_evol (or b_e) and Q (see get_fish).
        kernels, bk_kernels, terms, bk_terms: the signal, as get_fish.
        """
        bias_prior = lf_priors.resolve_bias_prior(bias_prior, kwargs)
        if not isinstance(param_list, list):
            param_list = [param_list]

        per_bin_params = self._per_bin_params(per_bin_params, param_list)

        kernels, bk_kernels, terms, bk_terms = resolve_signal(kernels, bk_kernels, terms, bk_terms, pkln, bkln)

        N_A = len(param_list)
        N_B = len(per_bin_params)
        N_bins = len(self.z_bins)

        all_param_list = param_list + per_bin_params

        # forward-modelled luminosity-function prior on the per-bin b_e/Q blocks (see get_fish) - for each entry, its
        # marginal on the entry's bins (see docstring). Built before the precompute, so a bad bias_prior fails fast, with
        # the LF push-forward drawn and delta_b's sigma_b^2 computed once rather than per entry
        entries = [np.arange(k + 1) if cumulative else np.array([k]) for k in range(N_bins)]  # bins 0..k, or bin k
        prior = self._per_bin_prior(per_bin_params, bias_prior)

        # each bin's global, cross and per-bin Fisher blocks
        F_AA = np.zeros((N_bins, N_A, N_A))
        F_AB = np.zeros((N_bins, N_A, N_B))
        F_BB = np.zeros((N_bins, N_B, N_B))

        def assemble_bin(k: int, derivs: list, inv_covs: list) -> None:
            """Bin k's blocks as soon as it is precomputed - so its non-Gaussian inverse covariance can be dropped (see
            _precompute_derivatives_and_covariances)"""
            i_A, i_B = range(N_A), range(N_A, N_A + N_B)  # global and per-bin params in all_param_list
            F_AA[k] = self._fisher_block(derivs, inv_covs, k, i_A, i_A, pkln, bkln)

            if N_B:
                F_AB[k] = self._fisher_block(derivs, inv_covs, k, i_A, i_B, pkln, bkln)
                F_BB[k] = self._fisher_block(derivs, inv_covs, k, i_B, i_B, pkln, bkln)

        derivs, inv_covs = self._precompute_derivatives_and_covariances(
            all_param_list,
            terms,
            cov_terms,
            pkln,
            bkln,
            t,
            r,
            s,
            sigma=sigma,
            verbose=verbose,
            all_tracer=all_tracer,
            use_cache=use_cache,
            bk_terms=bk_terms,
            bk_param_list=all_param_list,
            pinv_rtol=pinv_rtol,
            kernels=kernels,
            bk_kernels=bk_kernels,
            bin_done=assemble_bin,
            **kwargs,
        )
        self.derivs = derivs
        self.inv_covs = inv_covs  # without the non-Gaussian inverses, dropped bin by bin

        F_out = []  # F_out[k] uses bins 0..k, or bin k alone
        for bins in entries:
            F = F_AA[bins].sum(axis=0)
            if N_B:  # Schur complement over the entry's whole per-bin block, as get_fish
                F_AB_b, F_BB_b = self._join_per_bin_blocks(F_AB[bins], F_BB[bins], self._marginal_prior(prior, bins))
                F, _, _ = self._schur(F, F_AB_b, F_BB_b, precondition)
            F_out.append(F)

        config = {"terms": terms, "pkln": pkln, "bkln": bkln, "t": t, "r": r, "s": s, "sigma": sigma, "bias": None}
        config.update(kernels=kernels, bk_kernels=bk_kernels, bk_terms=bk_terms)
        config.update(mu_grid=kwargs.get("mu_grid"), bk_mu_grid=kwargs.get("bk_mu_grid"))

        return [FisherMat(F_out[k], self, param_list, config=config, precondition=precondition) for k in range(N_bins)]

    def best_fit_bias(
        self, param: str | list[str], bias_term: str | list[str], **kwargs: Any
    ) -> tuple[dict[str, Any], np.ndarray]:
        """Get best fit bias on one parameter if a particular contribution is ignored
        New, more efficient method uses FisherMat instance - basically is just a little wrapper of get fish method.
        bfb is a dictionary and if bias_term is a list - bfb is the sum from all the terms.
        kwargs: get_fish's - the signal (kernels, terms, pkln, ...) and the rest of the set-up."""

        fish_mat = self.get_fish(param, bias_list=bias_term, **kwargs)

        bfb = fish_mat.conditional_bias[-1]  # is list containing a dictionary for each bias term
        fish = np.diag(fish_mat.fisher_matrix)  # is array - ignore marginalisation

        return bfb, fish

    def get_fish_list(
        self,
        param_list: list[str],
        grid: dict[str, Any],
        survey_func: Callable | None = None,
        forecast_kwargs: dict[str, Any] | None = None,
        verbose: bool = True,
        **kwargs: Any,
    ) -> FisherList:
        """Fisher matrices over a grid of settings - e.g. flux cuts and splits, or kmax.

        grid: {axis name: values} - the FisherList has one axis per key, in order.
            Axes named after a FullForecast or get_fish argument (kmax_func, N_bins, terms, ...) go there,
            the rest to survey_func.
        survey_func: survey_func(cosmo, **point) -> survey params (or a list), or None to skip the point.
            e.g. lambda cosmo, cut, split: SurveyParams.Euclid(cosmo, cut=cut).BF_split(split) if split > cut else None
        forecast_kwargs: override the FullForecast settings, which otherwise follow this forecast
        kwargs: passed to get_fish at every point
        """
        forecast_params = inspect.signature(FullForecast.__init__).parameters.keys() - {"self", "cosmo_funcs"}
        fish_params = inspect.signature(self.get_fish).parameters.keys() - {"param_list", "kwargs"}
        survey_axes = [ax for ax in grid if ax not in forecast_params and ax not in fish_params]
        if survey_axes and survey_func is None:
            raise ValueError(f"Grid axes {survey_axes} are not FullForecast or get_fish arguments - need survey_func")

        base_kwargs = {**self.settings(), **(forecast_kwargs or {})}

        shape = tuple(len(values) for values in grid.values())
        fish_list = np.full(shape, None, dtype=object)
        for idx in tqdm(np.ndindex(shape), total=int(np.prod(shape)), disable=not verbose):
            point = {ax: values[i] for (ax, values), i in zip(grid.items(), idx)}

            cosmo_funcs = self.cosmo_funcs
            if survey_func is not None:
                survey = survey_func(self.cosmo_funcs.cosmo, **{ax: point[ax] for ax in survey_axes})
                if survey is None:
                    continue
                # the cosmology is the same at every point - only the survey moves
                cosmo_funcs = utils.copy(self.cosmo_funcs).update_survey(survey, verbose=False)

            forecast = FullForecast(
                cosmo_funcs, **{**base_kwargs, **{ax: v for ax, v in point.items() if ax in forecast_params}}
            )
            fish_kwargs = {**kwargs, **{ax: v for ax, v in point.items() if ax in fish_params}}
            fish_list[idx] = forecast.get_fish(param_list, verbose=False, **fish_kwargs)

        return FisherList(fish_list, self, param_list, grid)

    def sampler(self, param_list: list[str], **kwargs: Any) -> Sampler:
        """Define Sampler instance which is used for MCMC samples - kwargs are Sampler's, defaults and all"""
        return Sampler(self, param_list, **kwargs)
