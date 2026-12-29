"""
Halo Mass Function (HMF) multiplicity functions and halo bias models.

Multiplicity functions:
    - Tinker et al. 2010 (arXiv:1001.3162)
    - Sheth-Tormen (arXiv:astro-ph/9901122)

Halo Mass Function:
    - n_h(zz) - R, M, sigma_R are all defined/computed as arrays in HMF

Bias models:
    - Lagrangian bias from Numeric or analytic derivatives of multiplicity functions
"""

from __future__ import annotations

import numpy as np
import scipy.special as sp
from scipy.integrate import simpson

from cosmo_wap.lib import utils


def sigma_R_n(cosmo_funcs, R: np.ndarray, n, K_MIN: float = 5e-5, N_k: int = 200) -> np.ndarray:
    """
    Compute sigma^2 for a given radius and n, i.e. does integral over k.
    Vectorised over R using Simpson's rule on a log-spaced k-grid.

    `n` may be a sequence, returning one row per moment. Only k**(2+n) depends on it, so
    the three moments _setup_hmf wants cost barely more than one: 13.1 ms -> 3.7 ms, of
    which the k grid, P(k) and the window are shared (cosmo_funcs.Pk is itself vectorised,
    so it wants one array call rather than N_k scalar ones).
    """
    k = np.logspace(np.log10(K_MIN), np.log10(cosmo_funcs.K_MAX), N_k)
    pk_arr = cosmo_funcs.Pk(k)
    kR = k[:, None] * R[None, :]  # (Nk, NR)
    W2 = (3.0 * (np.sin(kR) - kR * np.cos(kR)) / kR**3) ** 2

    def moment(ni):
        integrand = k[:, None] ** (2 + ni) * pk_arr[:, None] * W2
        return simpson(integrand, x=k, axis=0) / (2.0 * np.pi**2)

    return moment(n) if np.ndim(n) == 0 else np.array([moment(ni) for ni in n])


class HMF:
    def __init__(self, cosmo_funcs, hmf="Tinker10"):
        self.cosmo_funcs = cosmo_funcs

        # setup HMF prerequisites if not already computed
        if not hasattr(cosmo_funcs, "delta_c"):
            self._setup_hmf()

        self.delta_c = cosmo_funcs.delta_c

        # peak height (z,R)
        self.nu_func = lambda xx: self.delta_c / np.sqrt(self.cosmo_funcs.sig_R["0"](xx))  # interpolate along z

        if hmf == "Tinker10":
            self.multiplicity = self.multiplicity_Tinker10
            self.lagbias = self.LagBias_Tinker10(self)
        elif hmf == "ST":
            self.multiplicity = self.multiplicity_ST
            self.lagbias = self.LagBias_ST(self)
        else:  # we could easily integrate HMcode for literature HMFs
            self.multiplicity = self.multiplicity_Tinker10
            self.lagbias = self.LagBias(
                self
            )  # do numerics derivs of multiplicity - default is tinker2010 mass function

    def _setup_hmf(self, R=None):
        """
        Setup for HMF stuff and store some computation - cosmology stuff
        """
        cf = self.cosmo_funcs
        if R is None:
            # 100 pts under-resolves the HOD mass cutoff: n_g(z) picks up ~5% quantisation
            # noise, which b_e amplifies via the near-cancelling 1/(H*chi) term at low z.
            # 800 is converged there (2400 agrees to 3 s.f.); interior biases need far less.
            R = np.logspace(-1.5, 1.5, 800)  # radius [Mpc/h]
        cf.R = R

        # precompute sigma^2 - for HMF. One call: the three moments share everything but k**n
        cf.sigmaR0, cf.sigmaR1, cf.sigmaR2 = sigma_R_n(cf, R, (0, -1, -2))

        # store sigmas as functions of (R,) for scalar z or (R,z) for array z
        cf.sig_R = {}
        cf.sig_R["0"] = lambda xx: cf.sigmaR0[:, None] * np.atleast_1d(cf.D(xx))[None, :] ** 2
        cf.sig_R["1"] = lambda xx: cf.sigmaR1[:, None] * np.atleast_1d(cf.D(xx))[None, :] ** 2
        cf.sig_R["2"] = lambda xx: cf.sigmaR2[:, None] * np.atleast_1d(cf.D(xx))[None, :] ** 2

        cf.delta_c = 1.686  # from spherical collapse model

        # for critical density
        GG = 4.300917e-3  # [pc M_sun^-1 (km/s)^2]
        G = GG / (1e6 * cf.c**2)  # gravitational constant # [Mpc M_sun^-1]
        cf.rho_crit = lambda xx: (
            3 * (cf.H_c(xx) * (1 + xx)) ** 2 / (8 * np.pi * G)
        )  # in units of h^2 Mo/ Mpc^3 where Mo is solar mass
        cf.rho_m = lambda xx: cf.rho_crit(xx) * cf.Om_m(xx)  # in units of h^2 Mo/ Mpc^3

        # M_halo - mass enclosed within the radius
        cf.M_halo = (4 * np.pi * cf.rho_m(0) * R**3) / 3  # [M_sun/h] - array in R

    #######################################  Which HMF: f(nu)
    def halo_bias_params(self, zz: float) -> tuple[float, float, float, float, float]:
        """
        Define initial free parameters from Tinker 2010 table 4, Delta=200
        """
        # alpha0 = 0.368
        beta0 = 0.589
        gamma0 = 0.864
        eta0 = -0.243
        phi0 = -0.729

        # alpha,beta,gamma,eta,psi
        beta = beta0 * (1 + zz) ** (0.2)
        gamma = gamma0 * (1 + zz) ** (-0.01)
        eta = eta0 * (1 + zz) ** (0.27)
        phi = phi0 * (1 + zz) ** (-0.08)

        alpha = 1 / (
            2 ** (eta - phi - 0.5)
            * beta ** (-2 * phi)
            * gamma ** (-0.5 - eta)
            * (2**phi * beta ** (2 * phi) * sp.gamma(eta + 0.5) + gamma**phi * sp.gamma(0.5 + eta - phi))
        )

        return alpha, beta, gamma, eta, phi

    def multiplicity_Tinker10(self, zz: float) -> np.ndarray:
        alpha, beta, gamma, eta, psi = self.halo_bias_params(zz)
        nu = self.nu_func(zz)

        return nu * alpha * (1 + (beta * nu) ** (-2 * psi)) * nu ** (2 * eta) * np.exp(-gamma * nu**2 / 2)

    def multiplicity_ST(self, zz: float) -> np.ndarray:
        A = 0.3221
        p = 0.3
        a = 0.707  # 1

        nu = self.nu_func(zz)

        part1 = A * (1 + (a * nu**2) ** (-p))
        part2 = nu * (2 * a / (np.pi)) ** (1 / 2) * (np.exp(-a * nu**2 / 2))
        return part1 * part2

    #############################################################################################
    @utils.array_memo()
    def n_h(self, zz: float | np.ndarray) -> np.ndarray:
        """
        define halo mass function - number density of halos per unit mass - Tinker10
        Return array in (R,z)

        Memoised: a pure function of zz once the cosmology is built, but PBBias asks for it
        159 times over two distinct redshift arrays - mostly inside the HOD fit, whose
        parameters this does not depend on. Worth ~18 ms of a ~130 ms compute_bias build.
        """
        sig_R = self.cosmo_funcs.sig_R["0"](zz)  # array in R,z
        M = self.cosmo_funcs.M_halo[:, None]  # (R,1) for broadcasting
        # derivative of sigma wrt to M
        dSdM = np.gradient(np.sqrt(sig_R), self.cosmo_funcs.M_halo, axis=0)  # 2D array R,z

        return (self.cosmo_funcs.rho_m(0) / M) * self.multiplicity(zz) * np.abs(dSdM) / np.sqrt(sig_R)

    ###############################################################################################
    # get langrangian and then eulerian biases
    class LagBias:
        """
        Get numeric local-in-matter bias expansion - from derivatives of the multiplicity function - e.g. see Appendix C arXiv:1911.03964v3
        """

        def __init__(self, parent_class):
            self.pc = parent_class

        def get_bn(self, zz, N):
            coef = (-self.pc.nu_func(zz)) ** N / (self.pc.delta_c**N * self.pc.multiplicity(zz))
            # computes derivatives of the multiplicity function
            deriv = self.pc.multiplicity(zz)
            dnu = np.gradient(self.pc.nu_func(zz), axis=0)  # nu is (R,z), so divide each redshift by its own spacing
            for _ in range(N):
                deriv = np.gradient(deriv, axis=0) / dnu

            return coef * deriv

        def b1(self, zz):
            return self.get_bn(zz, 1)

        def b2(self, zz):
            return self.get_bn(zz, 2)

    # get langrangian biases from either numerical or analytic derivatives of the multiplicity function
    # e.g. see Appendix C arXiv:1911.03964v3
    class LagBias_Tinker10:
        """
        define lagrangian biases in terms of z, M and the halo bias params - these are all arrays in (z,R)

        b1/b2 are memoised: the Newton solve in the HOD fit re-evaluates them at the same
        redshift on every iteration, 74 calls per build. Worth ~10 ms.
        """

        def __init__(self, parent_class):
            self.pc = parent_class

        @utils.array_memo()
        def b1(self, zz):
            _, beta, gamma, eta, psi = self.pc.halo_bias_params(zz)
            nu = self.pc.nu_func(zz)
            delta_c = self.pc.delta_c
            return (2 * psi) / (delta_c * ((beta * nu) ** (2 * psi) + 1)) + (gamma * nu**2 - 2 * eta - 1) / delta_c

        @utils.array_memo()
        def b2(self, zz):
            _, beta, gamma, eta, psi = self.pc.halo_bias_params(zz)
            nu = self.pc.nu_func(zz)
            delta_c = self.pc.delta_c
            return (2 * psi * (2 * gamma * nu**2 - 4 * eta + 2 * psi - 1)) / (
                delta_c**2 * ((beta * nu) ** (2 * psi) + 1)
            ) + (gamma**2 * nu**4 - 4 * gamma * eta * nu**2 - 3 * gamma * nu**2 + 4 * eta**2 + 2 * eta) / delta_c**2

    class LagBias_ST:  # Sheth-Tormen mass functions biases
        """
        define lagrangian biases in terms of z,M and the halo bias params - these are all arrays in (z,M)
        """

        def __init__(self, parent_class):
            self.pc = parent_class

        def b1(self, zz):
            # A = 0.322
            p = 0.3
            q = 0.707
            nu = self.pc.nu_func(zz)
            delta_c = self.pc.delta_c

            return (q * nu**2 - 1) / delta_c + 2 * p / (delta_c * (1 + (q * nu**2) ** p))

        def b2(self, zz):
            # A = 0.322
            p = 0.3
            q = 0.707
            nu = self.pc.nu_func(zz)
            delta_c = self.pc.delta_c

            part1 = q * nu**2 * (q * nu**2 - 3) / delta_c**2
            part2 = (1 + 2 * p + 2 * (q * nu**2 - 1)) * (2 * p) / (delta_c**2 * (1 + (q * nu**2) ** p))
            return part1 + part2
