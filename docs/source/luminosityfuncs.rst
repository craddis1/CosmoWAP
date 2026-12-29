Luminosity Functions
====================

CosmoWAP includes luminosity function classes that compute number densities, magnification bias Q, and evolution bias for a given model. See `arXiv:2107.13401 <https://arxiv.org/abs/2107.13401>`_ for an overview.

**Key definitions** (for flux-limited surveys):

.. math::

   b_e = -\frac{\partial \ln \bar{n}_g}{\partial \ln(1+z)}\bigg|_{L_c}, \quad
   Q = -\frac{\partial \ln \bar{n}_g}{\partial \ln L_c}\bigg|_z

Here :math:`\bar n_g(z,L_c)` is the comoving number density above the luminosity threshold. At a fixed observed flux cut, :math:`L_c(z)` moves with redshift, so ``get_be`` corrects the total number-density derivative:

.. math::

   b_e = -\frac{d\ln\bar n_g(z,L_c(z))}{d\ln(1+z)}\bigg|_{F_c}
         - Q\frac{d\ln L_c}{d\ln(1+z)}\bigg|_{F_c}.

The magnitude-limited classes apply the same correction, including their K-correction.

Flux-Limited Luminosity Functions
---------------------------------

.. note::

   The two families split on flux/luminosity-space against magnitude/magnitude-space, not on
   whether a K-correction applies - both expose a ``K(z)`` in magnitudes, so they can be compared
   directly. It is zero by default for the flux-limited family, because an emission line's
   integrated flux relates to its luminosity bolometrically; the continuum ``WISELuminosityFunction``
   overrides it.

Surveys selecting above a limiting flux F_c, handled by ``FluxLimitedLuminosityFunction``. The
Model 1-3 classes below are Hα line models (Euclid, Roman); ``WISELuminosityFunction`` is a
continuum one (SPHEREx). See Pozzetti et al. (2016) [arXiv:1603.01453] for the Hα model details:

.. math::

   \Phi(z, y) = \phi^*(z) \, g(y), \quad y \equiv L/L^*

where the shape function g(y) and characteristic density φ∗(z) are model-dependent.

.. py:class:: lib.luminosity_funcs.Model1LuminosityFunction(cosmo)

   Standard Schechter function with g(y) = y^α exp(-y), α = -1.35. Pozzetti et al. (2016) [arXiv:1603.01453] Model 1.

.. py:class:: lib.luminosity_funcs.Model2LuminosityFunction(cosmo)

   Schechter function g(y) = y^α exp(-y), α = -1.40, with a constant φ*(z) (no density evolution) and a quadratic-in-z characteristic luminosity peaking at z_break: log₁₀ L*(z) = -c (z - z_break)² + log₁₀ L*_break. Pozzetti et al. (2016) [arXiv:1603.01453] Model 2.

.. py:class:: lib.luminosity_funcs.Model3LuminosityFunction(cosmo)

   Broken power-law fit to luminosity function data with g(y) = y^α / (1 + (e - 1) * y^ν) (α = -1.587, ν = 2.288). Updated model from [arXiv:1910.09273] with reduced redshift range.

**Methods:**

.. method:: luminosity_function(L, zz)

   Compute Φ(L, z) [h³/Mpc³].

.. method:: number_density(F_c, zz)

   Integrate luminosity function above flux cut F_c [erg/cm²/s].

.. method:: get_Q(F_c, zz)

   Magnification bias: Q = y_c g(y_c) / G(F_c, z).

.. method:: get_nQ(F_c, zz)

   Number density and magnification bias together, sharing a single luminosity
   integral - cheaper than separate ``number_density``/``get_Q`` calls when both
   are needed.

.. method:: get_be(F_c, zz)

   Evolution bias from number density evolution and Q.

.. method:: get_b_1(F_c, zz)

   Linear bias of the sample above the cut, :math:`\int_{L_c}\phi(L)\,b_1(L)\,\mathrm{d}L / \int_{L_c}\phi(L)\,\mathrm{d}L` (eq. 15 of `arXiv:1909.12069 <https://arxiv.org/abs/1909.12069>`_), with the differential :math:`b_1(L)` fit of their Table 1 - their Table 2 is already the cumulative :math:`b(>L)`.

.. method:: shift_cut(F_c, dlnL)

   Flux cut whose :math:`L_c` is :math:`e^{\rm dlnL}` times that of ``F_c`` at every z - used by ``lum_derivs``.

.. py:class:: lib.luminosity_funcs.WISELuminosityFunction(cosmo)

   2.4 µm galaxy luminosity function from `Lake et al. (2018) <https://arxiv.org/abs/1702.07829>`_,
   used for SPHEREx. Schechter shape g(y) = y^α exp(-y) with α = -1.050, but with both Schechter
   parameters evolving in lookback time t_L rather than redshift (their Eq. 8):

   .. math::

      \phi^*(z) = \phi_0 e^{-R_\phi t_L}, \quad
      L^*(z) = L_0 e^{-R_L t_L}\left(1 - \frac{t_L}{t_0}\right)^{n_0}

   where t₀ is the time of first light, set to t_L(z_recom). Parameters are their "High z Prior"
   chain (Tables 5 and 6), which they state is the canonical one of the work. Luminosities are in
   10¹⁰ L_2.4µm,⊙ h⁻² rather than erg/s, and the flux cut is νF_ν [erg/cm²/s] at 2.4 µm.

   Unlike the Hα models this class defines no ``get_b_1`` - SPHEREx supplies its own linear bias.

   Because L* here is a *specific* (per-Hz) luminosity, the flux-to-luminosity conversion carries
   a K-correction that the Hα models do not need - an emission line's integrated flux relates to
   its luminosity bolometrically, a continuum's does not. From
   :math:`F_\nu(\nu_o) = (1+z) L_\nu([1+z]\nu_o) / (4\pi d_L^2)` the class applies the
   :math:`1/(1+z)` bandwidth factor and no colour term, i.e. the flat-:math:`F_\nu` convention
   that :py:class:`lib.luminosity_funcs.LBGLuminosityFunction` writes as :math:`K(z) = -2.5\log_{10}(1+z)`. Neglecting
   the colour term matters at high z: a fixed observed 2.4 µm probes rest-frame 2.4/(1+z) µm,
   which by z ~ 4 is optical light on the far side of the 1.6 µm stellar bump from where L* is
   defined. Lake et al. avoid the approximation by carrying an SED library instead.

.. warning::

   The fit is calibrated on z ≲ 1 data: every source is brighter than 80 µJy in W1 and the
   deepest bin is 0.7 < z ≤ 1.0. Use above that redshift, as :py:class:`SurveyParams.SPHEREx`
   does, is an extrapolation - the L*(z) turnover near z ~ 2.5 in particular is a property of
   the model, not of the data.

Magnitude-Limited Luminosity Functions
--------------------------------------

If a survey measures galaxy fluxes in fixed wavelength bands, this leads to a K-correction
for the redshifting effect on the bands. In that case, it is standard to work in terms of
dimensionless magnitudes.

Here these surveys detect objects brighter than a maximum limiting apparent magnitude (m_c), which is linked to the threshold absolute magnitude:

.. math::

   M_c(z) = m_c - 5 \log_{10}\left[\frac{d_L(z)}{10\,\mathrm{pc}}\right] - K(z)

These work with Schechter-type luminosity functions,

.. math::

    \Phi(z, y) = \phi^*(z)\, g(y), \quad y \equiv M - M^*(z),

where :math:`\phi^*(z)` and :math:`g(y)` are defined by the child class for a specific luminosity function. See `arXiv:2107.13401 <https://arxiv.org/abs/2107.13401>`_ for an overview.

.. py:class:: lib.luminosity_funcs.BGSLuminosityFunction(cosmo)

   DESI BGS r-band luminosity function. Schechter with α = -1.23, K(z) = 0.87z.

.. py:class:: lib.luminosity_funcs.LBGLuminosityFunction(cosmo)

   Lyman Break Galaxy UV luminosity function for MegaMapper. Parameters from `arXiv:1904.13378 <https://arxiv.org/abs/1904.13378>`_ (Table 3). K(z) = -2.5 log₁₀(1+z). Bias model from Eq. (2.7) - it is fit to samples limited at m, so ``get_b_1`` evaluates it at the cut rather than integrating over the luminosity function again.

**Methods:** Same as the flux-limited classes, but with magnitude cut ``m_c`` instead of flux cut.

For magnitude-limited surveys:

.. math::

   Q(z, m_c) = \frac{5}{2 \ln(10)} \frac{\Phi(z, M_c)}{\bar{n}_g(z, m_c)}

``get_be`` follows Eq. 3.6 of `arXiv:2107.13401 <https://arxiv.org/abs/2107.13401>`_ but with the K-correction term once - 3.6 as printed doubles it (cf. their 3.5), while their own fits use it once.

Usage
-----

.. code-block:: python

    from cosmo_wap.lib.luminosity_funcs import Model3LuminosityFunction
    from cosmo_wap.lib import utils
    import numpy as np

    cosmo = utils.get_cosmo()
    LF = Model3LuminosityFunction(cosmo)

    z = np.linspace(0.9, 1.8, 50)
    F_c = 2e-16  # erg/cm²/s

    # Number density
    n_g = LF.number_density(F_c, z)

    # Magnification and evolution biases
    Q = LF.get_Q(F_c, z)
    be = LF.get_be(F_c, z)

    # Linear bias - from a magnitude dependent parameterization
    b1 = LF.get_b_1(F_c, z)

Luminosity derivatives
----------------------

The second-order relativistic kernels (the betas) need derivatives of :math:`Q` and :math:`b_1` with respect to luminosity at the cut, and redshift derivatives at *fixed* luminosity (Appendix A of `arXiv:2011.13660 <https://arxiv.org/abs/2011.13660>`_, eqs A.29-A.31). ``lum_derivs`` computes these by central differences in :math:`\ln L` (``shift_cut`` moves the cut):

.. function:: lib.luminosity_funcs.lum_derivs(LF, cut, zz, h=0.01)

   :return: ``(dQ/dlnL, db_1/dlnL, dlnL_c/dz)`` - ``db_1/dlnL`` is ``None`` if ``LF`` has no ``get_b_1``. The last is how fast the cut moves at fixed flux or apparent magnitude: :math:`Q(z)` and :math:`b_1(z)` follow the cut, so ``lib.betas`` subtracts it to get the fixed-L time derivatives.

``SurveyParams`` stores them as ``dQ_dlnL``, ``db1_dlnL`` and ``dlnLc_dz`` (for bright-faint splits too) whenever a luminosity function is set; without one they are zero. ``db1_dlnL`` belongs to the luminosity function's :math:`b_1`, so it is zero with ``compute_bias=True``.

Forward-Modelled Evolution- and Magnification-Bias Priors
---------------------------------------------------------

The evolution bias :math:`b_e(z)` and magnification bias :math:`Q(z)` are derived from a
luminosity function whose shape parameters are themselves *fitted* with errors. CosmoWAP
propagates these fit errors onto :math:`b_e`/:math:`Q` with a Monte-Carlo push-forward,
following
HorizonGRound (`Wang, Beutler & Bacon 2020 <https://github.com/MikeSWang/HorizonGRound>`_,
`arXiv:2007.01802 <https://arxiv.org/abs/2007.01802>`_).

Each model stores its fitted parameters as attributes together with their diagonal
:math:`2\sigma` errors (``LF.fit_params`` / ``LF.fit_errors``). The forward model draws the
parameters from a Gaussian centred on the best fit,

.. math::

   \theta^{(i)} \sim \mathcal{N}(\hat{\theta},\, \Sigma_\theta), \qquad
   \Sigma_\theta = \mathrm{diag}\!\left[(\sigma^{2\sigma}_\theta / 2)^2\right],

and recomputes :math:`b_e(z)` and :math:`Q(z)` for each draw via the existing
``get_be`` / ``get_Q``. The spread of the resulting curves gives the joint
:math:`(b_e, Q)` covariance at each redshift (a full parameter covariance can be supplied
instead of the diagonal errors). Each draw moves the whole curve, so different redshifts are
strongly correlated too - 0.8 to 0.99 between the five Euclid bins for Model 3 - and the forecast
uses that full covariance across redshift.

.. py:class:: lib.lf_priors.LFBiasPrior(LF, evaluate, components, z_grid, *, errors=None, cov=None, sigma_level=2, n_samples=1000, seed=None, nugget=1e-6)

   Monte-Carlo push-forward of luminosity-function fit-parameter errors onto a prior on
   :math:`b_e(z)` and :math:`Q(z)`. Use :py:meth:`lib.lf_priors.LFBiasPrior.from_survey` to build it from a survey;
   key methods are ``mean(z)``, ``std(z)``, ``covariance(z)`` and ``joint_covariance(z)``, the covariance between
   every (redshift, component) pair. That matrix is close to singular - there are about as many large eigenvalues
   as fit parameters - so ``nugget``, a fraction of each entry's own variance, is added to its diagonal; for the
   Euclid Model 3 prior :math:`\sigma(f_{\rm NL})` moves by less than 1e-3 between ``nugget=0.1`` and ``1e-6``.

   .. classmethod:: from_survey(survey, **kwargs)

      Build the prior from a survey's luminosity function, including bright/faint correlations for a split survey. Keyword arguments such as ``n_samples`` and ``seed`` are passed to the prior constructor.

.. code-block:: python

    from cosmo_wap.lib.lf_priors import LFBiasPrior

    sp = cw.SurveyParams.Euclid(cosmo)            # Model 3 Hα luminosity function
    prior = LFBiasPrior.from_survey(sp, n_samples=2000)

    be_mean, Q_mean = prior.mean(z, names=["be", "Q"])   # forward-modelled means
    be_std, Q_std = prior.std(z, names=["be", "Q"])      # 1σ errors on b_e, Q
    cov = prior.covariance(z, names=["be", "Q"])         # (len(z), 2, 2) joint (b_e, Q) covariance

Pass ``names`` to select the components and their order; without it these methods return every component in ``prior.components``.

All three Hα models carry fit errors. Over the Euclid range :math:`0.9 < z < 1.8` the propagated
:math:`1\sigma` errors are:

=========  =====================  ======================  ====================================================
Model      :math:`\sigma(b_e)`    :math:`\sigma(Q)`       Driven by
=========  =====================  ======================  ====================================================
Model 1    0.4 - 0.9              0.2 - 0.4               :math:`b_e` error peaks near the :math:`z_b` break in :math:`\phi^*(z)`
Model 2    ~0.8                   ~0.2                    ``alpha``, ``log_L_star_break`` and the quadratic ``c``
Model 3    0.7 - 1.2              0.26 - 0.31             the broad ``beta`` and ``nu`` uncertainties
=========  =====================  ======================  ====================================================

The constant ``log_phi_star`` cancels in the bias, which is why Model 2 (no density evolution)
is driven by its remaining parameters alone. The Model 3 case is shown below:

.. image:: images/lumfunc_be_Q_errors.png
   :width: 100%
   :alt: Forward-modelled b_e(z) and Q(z) with 1σ and 2σ error bands.

The same object feeds the forecast as a prior on the per-bin :math:`b_e`/:math:`Q`. In the
Fisher matrix the inverse of the joint covariance is added onto the per-bin block, coupling the bins, and
in the MCMC sampler it is added as a Gaussian penalty on the per-bin :math:`b_e`/:math:`Q`
amplitudes:

.. code-block:: python

    from cosmo_wap.forecast import FullForecast

    forecast = FullForecast(cw.ClassWAP(cosmo, sp), kmax_func=0.1, N_bins=4)
    # Fisher: inject the prior into the per-bin b_e/Q block
    fish = forecast.get_fish("fNL", kernels=["N", "Loc", "LP"], pkln=[0, 2],
                             per_bin_params=["be", "Q"], bias_prior=True)

    # MCMC sampler: add it as a Gaussian prior likelihood (mirrors planck_prior)
    sampler = forecast.sampler(["fNL"], kernels=["N", "Loc", "LP"], pkln=[0, 2],
                               per_bin_params=["be", "Q"], bias_prior=True)

Passing ``bias_prior=True`` builds the prior from the survey's luminosity function.
The old keyword ``lf_prior`` still works in ``get_fish``, ``get_cumulative_fish`` and ``sampler``.
Use one spelling per call. For an existing Cobaya chain, keep the original spelling so its
likelihood name stays the same.
The sampler uses the same Monte Carlo draws for the Fisher proposal and the likelihood.
``Sampler.save()`` stores the resulting prior Fisher matrix in absolute bias units, including
any GP contribution. Load with the same survey and bin centres to reuse it without drawing again.
For separate forecast calls, pass a pre-built ``LFBiasPrior`` to share draws across calls.

A bright/faint split is handled (on both the Fisher and sampler paths) via
the per-tracer components ``["Xbe", "Ybe", "XQ", "YQ"]``, keeping the bright–faint
correlation induced by the shared luminosity function:

.. code-block:: python

    survey_bf = cw.SurveyParams.Euclid(cosmo).BF_split(5e-16)
    forecast_bf = FullForecast(cw.ClassWAP(cosmo, survey_bf), kmax_func=0.1, N_bins=4)
    sampler = forecast_bf.sampler(["fNL"], kernels=["N", "Loc", "LP"], pkln=[0, 2], all_tracer=True,
                               per_bin_params=["Xbe", "XQ", "Ybe", "YQ"], bias_prior=True)

To avoid rebuilding the Monte-Carlo push-forward on every call, build it once and pass the
object in:

.. code-block:: python

    from cosmo_wap.lib.lf_priors import LFBiasPrior

    bias_prior = LFBiasPrior.from_survey(sp, n_samples=1000, seed=0)
    fish = forecast.get_fish("fNL", kernels=["N", "Loc", "LP"], pkln=[0, 2],
                             per_bin_params=["be", "Q"], bias_prior=bias_prior)

Gaussian-Process Selection Priors
---------------------------------

``SelectionPrior`` and ``ConstantBiasPrior`` treat each redshift bin on its own, and the push-forward
correlates bins only through the fitted form of the luminosity function. A ``GPBiasPrior`` instead treats
each selection function as a Gaussian process about its fiducial, so the bins are correlated: a history that moves
smoothly with redshift costs less than the same shifts made bin by bin, and one that wiggles costs
more. Each component (``n_evol``, ``be`` or ``Q``) is an independent GP in :math:`x = \ln(1+z)`, with
pointwise width :math:`s(z)` and correlation length :math:`\ell`, through a Matérn-5/2 kernel:

.. math::

   \mathrm{Cov}[X(z_i), X(z_j)] = s(z_i)s(z_j) \left(1 + r + \tfrac{r^2}{3}\right) e^{-r}, \qquad
   r = \frac{\sqrt{5}\,|x_i - x_j|}{\ell}.

:math:`\ell = 0` leaves the bins independent, the same as ``ConstantBiasPrior`` with the same widths.
Using :math:`\ln(1+z)` measures the separation in e-folds of expansion.
Very long correlation lengths can make even the Matérn-5/2 covariance numerically singular.

.. py:class:: lib.lf_priors.GPBiasPrior(widths, length)

   :param dict widths: Finite, positive pointwise :math:`1\sigma` per component in absolute units, e.g. ``{"be": 10, "Q": 1}``.
      Each value can be a number or a function of the array of bin centres returning the width at each redshift.
      An untagged name also serves either tracer of a split (``"Q"`` gives ``XQ`` and ``YQ``, each its own GP);
      a tagged one (``"YQ"``) sets only that tracer.
   :param float length: Finite, non-negative correlation length :math:`\ell` in :math:`\ln(1+z)`, shared by
      every component. Pass ``0`` for independent bins.

   ``correlation(z)`` gives the redshift correlation matrix. All four priors on this page implement
   ``joint_covariance(z, names)``. For ``N`` bins and ``m`` names it returns an ``(N*m, N*m)`` matrix
   ordered by bin, then by the order of ``names``. For example, ``["be", "Q"]`` gives
   ``be[0], Q[0], be[1], Q[1], ...``. The per-redshift ``covariance()`` methods still return
   ``(N, m, m)`` blocks.

It goes into the forecast through ``bias_prior`` like the others. The keys must match the selection basis
in ``per_bin_params`` - ``"be"`` with ``["be", "Q"]``, ``"n_evol"`` with ``["n_evol", "Q"]`` - and a width
that matches no per-bin parameter raises an error rather than being dropped:

.. code-block:: python

    from cosmo_wap.lib.lf_priors import GPBiasPrior

    gp = GPBiasPrior({"be": 10.0, "Q": 1.0}, length=0.2)

    fish = forecast.get_fish("fNL", kernels=["N", "Loc", "LP"], pkln=[0, 2],
                             per_bin_params=["b_1", "be", "Q"], bias_prior=gp)
    cum = forecast.get_cumulative_fish("fNL", kernels=["N", "Loc", "LP"], pkln=[0, 2],
                                       per_bin_params=["be", "Q"], bias_prior=gp)
    sampler = forecast.sampler(["fNL"], kernels=["N", "Loc", "LP"], pkln=[0, 2],
                               per_bin_params=["be", "Q"], bias_prior=gp)

In the Fisher matrix the GP fills in the cross-bin part of the per-bin block, which is then marginalised
jointly (see :ref:`per-bin-marginalisation`); each cumulative entry uses the GP's marginal on its own bins.
In the sampler it is one Gaussian penalty over every bin's per-bin amplitudes.

For a 5% error on :math:`Q`, use the fiducial curve to convert the fractional error to an
absolute width at each bin centre. Here the error on ``n_evol`` stays constant.

.. code-block:: python

    Q = forecast.cosmo_funcs.survey[0].Q
    gp = GPBiasPrior({"n_evol": 0.5, "Q": lambda z: 0.05 * np.abs(Q(z))}, length=0.2)
    fish = forecast.get_fish("fNL", kernels=["N", "Loc", "LP"], pkln=[0, 2],
                             per_bin_params=["n_evol", "Q"], bias_prior=gp)

A list of priors adds their Fisher matrices over all bins. Each cumulative entry then marginalises
the combined prior over the omitted bins. This order matters when two priors constrain the same
component and correlate bins differently. For example, you can use different correlation lengths
for different components.

.. code-block:: python

    bias_prior = [GPBiasPrior({"be": 10}, length=0.2), GPBiasPrior({"Q": 1}, length=0.5)]
    fish = forecast.get_fish("fNL", kernels=["N", "Loc", "LP"], pkln=[0, 2],
                             per_bin_params=["be", "Q"], bias_prior=bias_prior)
