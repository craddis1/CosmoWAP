Forecasting
===========

The ``forecast`` module provides classes for Fisher matrix forecasting using power spectrum and bispectrum data.
``FullForecast`` is the main class for survey-level forecasts. Once initialised it computes Fisher matrices, SNRs and best-fit biases, and creates MCMC samplers.
The resulting posteriors can be plotted with the built-in ChainConsumer interface.

FullForecast
------------

.. py:class:: forecast.FullForecast(cosmo_funcs, kmax_func=None, s_k=2, nonlin=False, N_bins=None, bkmax_func=None, WS_cut=False, n_mu=24, n_phi=24, cov_ng=False, ng_kwargs=None, all_m=False, radial_window=False, bin_avg=True)

   Main class for full survey forecasts over redshift bins.

   **Parameters:**

   - **cosmo_funcs**: ``ClassWAP`` instance
   - **kmax_func**: Maximum k (float or callable ``kmax_func(z)``)
   - **s_k**: Linear k-bin width in units of the bin's fundamental mode: ``delta_k = s_k * k_f`` (default: 2). Larger values give a coarser grid
   - **nonlin**: Use HALOFIT power spectra (default: False)
   - **N_bins**: Number of redshift bins (default: auto)
   - **bkmax_func**: Separate kmax for bispectrum (default: same as kmax_func)
   - **WS_cut**: Apply wide-separation validity cuts (default: False)
   - **n_mu**, **n_phi**: Angular integration points for covariances (default: 24 - 8 leaves a ~2e-3 error)
   - **cov_ng**: Add the non-Gaussian covariance (default: False) - :math:`BB + PT` to the bispectrum's and, with Pk and Bk together, the Pk-Bk cross-covariance, so the joint data vector is inverted together. Couples triangle and :math:`k`-bins. See :ref:`cov-ng`.
   - **ng_kwargs**: Passed to ``BBCovBk`` with ``cov_ng`` - its quadrature ``n_mu``, ``n_psi``, ``n_delta`` and ``n_avg`` (default: ``None``, the converged defaults)
   - **all_m**: Bispectrum multipoles with every :math:`m = 0 \ldots \ell` of each :math:`\ell` in ``bkln`` (default: False). The :math:`m > 0` rows are the :math:`{\rm Re}\,Y_{\ell m}` projection :math:`(B_{\ell m} + (-1)^m B_{\ell,-m})/2` - :math:`B` is even under reflection through the triangle plane, so this carries all the information of :math:`\pm m`. Signal from ``bk_kernels`` only (the analytic ``bk_terms`` are :math:`m = 0`), so the GR amplitude is ``LP`` rather than ``GR1``/``GR2``. Works with the Fisher, ``Sampler`` and ``cov_ng``; rows with no signal on equal-sided triangles are dropped by the inverse. About 5x the covariance cost at :math:`\ell \le 2`.
   - **radial_window**: The Pk signal's integrated kernels (e.g. ``'I'``) as each bin sees them, through its radial depth (default: False) - see ``numeric_mu.pk.get_int_window``. The covariance always takes them so; the bispectrum signal does not yet.
   - **bin_avg**: The triangles each bispectrum bin is evaluated on (default: True). ``True`` (``'effective'``): the signal, its derivatives and the Gaussian covariance on each bin's effective triangle, and the :math:`B` in ``BBCovBk`` averaged over the bin. ``'exact'``: the signal and its derivatives averaged over :math:`4^3` nodes a bin instead, ~64x their cost - the covariances as ``True``. ``False`` (``'centre'``): all on the bin centres. The power spectrum follows: its signal, derivatives and covariance are averaged over each :math:`k`-shell's modes with ``True`` or ``'exact'``, and on the shell centres with ``False``. See :ref:`triangle-bins`.

   **Attributes:**

   - **z_bins**: Redshift bin edges, shape ``(N_bins, 2)``
   - **z_mid**: Bin centre redshifts
   - **k_max_list**: Maximum k per bin
   - **N_bins**: Number of bins

   **Methods:**

   .. method:: get_fish(param_list, kernels=None, cov_terms=None, pkln=None, bkln=None, m=0, all_tracer=False, verbose=True, sigma=None, bias_list=None, bk_bias_list=None, use_cache=True, bk_kernels=None, per_bin_params=None, marginalize_per_bin=True, precondition=True, pinv_rtol=1e-10, stencil=5, mu_grid=None, bk_mu_grid=None, bias_prior=False, terms=None, bk_terms=None, t=0, r=0, s=0, **kwargs)

      Compute Fisher matrix.

      :param list param_list: Global parameters - shared across all bins (e.g., ``['fNL', 'n_s']``)
      :param list kernels: The signal - numeric-:math:`\mu` kernel names (``'N'``, ``'LP'``, ``'I'``, the PNG shapes ``'Loc'``/``'Eq'``/``'Orth'``, or the finer ``'L'``/``'TD'``/``'ISW'``/``'kappa_g'``), computed via the fast kernel path - one :math:`P(k,\mu)` per tracer combination, projected onto each multipole (default: ``['N']``). E.g. ``kernels=['N','LP','I']`` replaces the analytic NPP/GR/IntNPP/IntInt terms. Also sets the bispectrum's - see ``bk_kernels``. ``[]`` for none. See :doc:`signal`.
      :param list cov_terms: Field-kernel names for the covariance, e.g. ``['N', 'LP']`` (default: ``['N']`` plus shot noise). Set separately from ``kernels``; see :doc:`covariance`.
      :param list mu_grid: ``[n_mu, GL, los_n, deg]`` controlling the numeric-:math:`\mu` grid used by ``kernels`` (default: ``[48, True, 8, 8]``)
      :param list bk_kernels: Numerical bispectrum kernels, e.g. ``['N', 'LP']`` (default: the local ones of ``kernels``). Integrated ones, e.g. ``'I'``, only when named here - see :ref:`available-terms`. ``[]`` for none, e.g. to use the analytic bispectrum through ``bk_terms``.
      :param terms: Analytic contributions summed onto the kernels - mainly the wide-separation ones the kernels do not have, e.g. ``'WSGR'`` (see :ref:`available-terms`). One that duplicates an active kernel (``NPP`` with ``'N'``, ...) raises an error.
      :param bk_terms: Separate analytic terms for the bispectrum (default: same as ``terms``)
      :param float t: LOS of the analytic power spectrum terms, :math:`t \in [0, 1]` (default ``None``: 0.5 for the monopole, 0 for the rest); ``r`` and ``s`` set the bispectrum's (see :doc:`bk`)
      :param list bk_mu_grid: ``[n_mu, n_phi]``, the :math:`(\mu, \phi)` grid used by ``bk_kernels`` (default: ``[16, 16]``; a ``None`` entry keeps its default). Local kernels without FoG are exact at ``[8, 8]``, about 1.7x faster - the ``Sampler`` default.
      :param bool all_tracer: Multi-tracer only: use the full data vector of every tracer combination (XX, XY, YY for Pk; XXX, XXY, XYY, YYY for Bk) rather than the cross-spectrum alone. ``all_tracer=8`` puts the tracers on the bispectrum legs every way (XXX, XXY, XYX, YXX, XYY, YXY, YYX, YYY, tracer i on :math:`k_i` with :math:`k_1 \ge k_2 \ge k_3`) - on a scalene triangle these are different observables. Where sides are equal some coincide, and the pseudoinverse drops the copies. The power spectrum treats it as ``True``; ``4`` is a synonym for ``True``.
      :param list pkln: Pk multipoles (e.g., ``[0, 2]``)
      :param list bkln: Bk multipoles (e.g., ``[0]``)
      :param bool verbose: Show progress
      :param float sigma: Fixed FoG dispersion in :math:`h^{-1}\mathrm{Mpc}`; ``None`` or zero disables damping. Applied to signal and covariance. See :ref:`forecast-fog`.
      :param bias_list: Analytic terms for best-fit bias calculation - the contributions the model neglects, e.g. ``'WSGR'`` (only evaluated against global params). See :doc:`bfb`.
      :param bk_bias_list: Override ``bias_list`` on the bispectrum side. When set, both lists are collapsed to a single composite (sum) and one combined bfb is returned.
      :param list per_bin_params: Parameters that take an independent value in each redshift bin (e.g., ``['b_1']``), or ``'delta_b'``, the bin's super-sample mode. See :ref:`per-bin-marginalisation`.
      :param bool marginalize_per_bin: If ``True`` (default) per-bin params are marginalised out via a Schur complement and the returned Fisher covers only ``param_list``. If ``False`` the full block matrix is returned with expanded names like ``b_1[k]``.
      :param bool precondition: Use diagonal preconditioning when inverting Fisher blocks (default: ``True``). Improves numerical stability for multi-tracer per-bin setups where parameter scales span many orders of magnitude.
      :param bias_prior: Prior on the per-bin selection functions (``n_evol`` or ``be``, and ``Q``): ``True`` for the luminosity-function prior, a pre-built ``LFBiasPrior``/``SelectionPrior``/``ConstantBiasPrior``, a ``GPBiasPrior``, or a list of these, whose prior Fishers add. See :doc:`luminosityfuncs`.
      :return: ``FisherMat`` object

   .. method:: get_cumulative_fish(param_list, per_bin_params=None, kernels=None, cov_terms=None, pkln=None, bkln=None, all_tracer=False, verbose=True, sigma=None, bk_kernels=None, precondition=True, pinv_rtol=1e-10, use_cache=True, cumulative=True, bias_prior=False, terms=None, bk_terms=None, t=0, r=0, s=0)

      Per-bin marginalised Fisher: returns a list of ``FisherMat``, one per redshift bin, with ``per_bin_params`` marginalised out in each bin. With ``cumulative=True`` (default) entry ``k`` uses bins ``0..k`` and the final entry matches ``get_fish(..., marginalize_per_bin=True)``; with ``cumulative=False`` entry ``k`` uses bin ``k`` alone. With a prior that couples bins (``LFBiasPrior``, ``GPBiasPrior``), each entry marginalises its bins' per-bin parameters jointly under the prior's marginal on those bins. See :ref:`per-bin-marginalisation`.

      :return: ``list[FisherMat]`` of length ``N_bins``

   .. method:: pk_SNR(term, pkln, **kwargs)
               bk_SNR(term, bkln, **kwargs)
               combined_SNR(term, pkln, bkln, **kwargs)

      Squared SNR per redshift bin for the power spectrum, the bispectrum, or both. See :doc:`snr` for the return convention and accumulation examples.
      ``term`` is an analytic contribution (``None`` for none), summed with ``kernels``/``mu_grid`` for Pk and ``bk_kernels`` for Bk - the SNR is of that contribution, so unlike ``get_fish`` the kernels have no default.

   .. method:: best_fit_bias(param, bias_term, **kwargs)

      Systematic parameter bias from neglecting a contribution. See :doc:`bfb`.

   .. method:: get_pk_bin(i=0)

      Get ``PkForecast`` for redshift bin ``i``.

   .. method:: get_bk_bin(i=0)

      Get ``BkForecast`` for redshift bin ``i``.

   .. method:: settings()

      Every ``FullForecast`` argument of this forecast but ``cosmo_funcs``, as a dict - ``FullForecast(cosmo_funcs, **forecast.settings())`` is the same forecast for another survey or cosmology, as ``get_fish_list`` and the ``Sampler``'s ``data_cosmo_funcs`` build them.

   .. method:: sampler(param_list, **kwargs)

      Create ``Sampler`` instance for MCMC - ``Sampler(forecast, param_list, **kwargs)``, so every keyword is the ``Sampler``'s, with its defaults (``R_stop=0.005``, ``max_tries=200``, ...). The usual ones:

      :param list kernels: The signal, as in ``get_fish`` (default: ``['N']``), with ``bk_kernels`` following it and the analytic ``terms``/``bk_terms`` summed on top. See :ref:`available-terms`.
      :param float sigma: Fixed FoG dispersion, as in ``get_fish``. Used for mock data, theory, likelihood covariance and the Fisher proposal; preserved by save/load.
      :param bias_prior: The same selection-function prior as in ``get_fish``. The sampler uses one prior matrix for the Fisher proposal and likelihood and saves it with the chain. The old ``lf_prior`` keyword remains available. See :doc:`luminosityfuncs`.

      :param list per_bin_params: Nuisance parameters (e.g. ``['b_1', 'Q', 'be']``) sampled independently per redshift bin and marginalised over. Each is expanded to one multiplicative amplitude per bin (``b_1_0``, ``b_1_1``, …, ref 1.0) applied to that bin's theory only. ``b_1`` gets a tight prior (0.8–1.2); selection functions like ``Q``/``be`` inherit the wide prior of their global ``A_Q``/``A_be`` amplitudes. For multi-tracer forecasts the tracer-prefixed names (``Xb_1``, ``YQ``, …) scale only that tracer's bias, while the bare names scale both tracers together - same convention as ``get_fish`` (see :ref:`per-bin params <per-bin-marginalisation>`).
      :param bool fisher_covmat: Seed cobaya's proposal with the joint inverse-Fisher covariance over global and per-bin nuisance parameters (default: ``True``). See :ref:`mcmc-sampling` for proposal behavior and fallback widths.
      :param data_cosmo_funcs: ``ClassWAP`` to build the mock data vector from instead of the forecast's own (default: ``None``). The theory, covariance and priors stay on the forecast's ``cosmo_funcs``, so the chains show the parameter shifts from fitting with the wrong model - e.g. data whose ``Q``/``be`` come from a different luminosity function. Must span the same redshift range; the binning and k-cuts are taken from the forecast. See :ref:`wrong-model-data`.
      :param bool drag: Use cobaya's fast/slow dragging (default: ``True``). Cosmological parameters form the slow block and all other sampled parameters (e.g. ``fNL``, bias and per-bin amplitudes) the fast block; the fast-block oversampling factor is measured automatically in ``run()``. See :ref:`fast-slow-dragging`.
      :param bool refit_HOD: Refit the HOD biases (``b_2`` and the PNG ``b_01``/``b_11``) at each sampled cosmology (default: ``False``). By default they are held at their fiducial values, as in the Fisher cosmology derivatives, which halves the cost of a slow step. ``b_1``, ``n_g``, ``Q`` and ``be`` are unaffected, as the HOD is fit to the survey's ``b_1`` and ``n_g`` (for ``Smith_BGS`` surveys ``Q``/``be`` also come from the HOD, so are held too). Only matters with ``compute_bias=True``.
      :param planck_prior: Add a Gaussian Planck 2018 prior on the sampled cosmology (default: ``False``). ``True`` uses the CMB-only covariance, ``"bao"`` the CMB + BAO one - see ``FisherMat.add_planck_prior``. The prior is also added to the ``fisher_covmat`` proposal.

Usage
~~~~~

.. code-block:: python

    import cosmo_wap as cw
    from cosmo_wap.lib import utils
    from cosmo_wap.forecast import FullForecast

    cosmo = utils.get_cosmo(h=0.67, Omega_m=0.31)
    survey = cw.SurveyParams.Euclid(cosmo)
    cosmo_funcs = cw.ClassWAP(cosmo, survey)

    forecast = FullForecast(cosmo_funcs, kmax_func=0.15, N_bins=4)

    # Fisher from Pk monopole + quadrupole
    fisher = forecast.get_fish(
        ["fNL_loc", "A_b_1", "A_Q", "A_be"],
        kernels=["N", "Loc", "LP", "I"],
        pkln=[0, 2],
        bkln=None
    )

    # Combined Pk + Bk
    fisher_combined = forecast.get_fish(
        ["fNL_loc", "A_b_1", "A_Q", "A_be"],
        kernels=["N", "Loc", "LP", "I"],
        pkln=[0, 2],
        bkln=[0]
    )

Available Parameters
~~~~~~~~~~~~~~~~~~~~

We can forecast over the core cosmological parameter as well as our bias parameters or simply some specific contribution

**Cosmological parameters:**

- ``A_s``, ``n_s``, ``h``, ``Omega_m``, ``Omega_cdm``, ``Omega_b``, ``sigma8``, ``w0``, ``wa``
- ``ln_A_s`` - :math:`\ln(10^{10}A_s)`, a drop-in replacement for ``A_s`` that is better conditioned numerically (use one or the other).

**Derived cosmological parameters:**

- ``gamma`` - growth index, :math:`f(z) = \Omega_m(z)^\gamma`. Fiducial is inferred from the fiducial :math:`f(z_{\rm mid})` and :math:`\Omega_m(z_{\rm mid})` (typically :math:`\approx 0.55`). When included, :math:`f(z)` is replaced by the parametric form and :math:`f_d`, :math:`f_{dd}` are rebuilt; :math:`D(z)` is left unchanged.
- ``S8`` - :math:`S_8 \equiv \sigma_8\sqrt{\Omega_m/0.3}`. Not a stencil parameter; obtained post-hoc from a Fisher run with both ``sigma8`` and ``Omega_m`` via :py:meth:`forecast.FisherMat.to_S8`.

**PNG amplitudes:**

- ``fNL`` (local), ``fNL_eq`` (equilateral), ``fNL_orth`` (orthogonal). ``fNL_loc`` is accepted as an alias for ``fNL``.

The signal must include the corresponding PNG contribution (``Loc``, ``Eq`` or ``Orth``), either in ``kernels`` or as an analytic term. Requesting a parameter does not add its contribution automatically; for example, the default ``kernels=['N']`` alone cannot constrain ``fNL``.

**Survey/nuisance parameters:**

- ``A_b_1``, ``A_b_2``, ``A_be``, ``A_Q`` (bias amplitude parameters)
- ``A_loc_b_01``, ``A_loc_b_11`` and the ``eq``/``orth`` equivalents, e.g. ``A_orth_b_11``, for the
  scale-dependent PNG biases - the non-local shapes need ``compute_bias=True``
- ``delta_b`` - the bin's super-sample mode, ``per_bin_params`` only (see :ref:`ssc-nuisance`)
- ``A_sigma`` - FoG amplitude, :math:`\sigma \to A_\sigma\sigma` on the fiducial ``sigma`` (see :ref:`forecast-fog`)

We can also refer to bias amplitude linked to one survey:
e.g.
- ``X_b_1``, ``Y_b_1``

``get_fish`` also takes the biases themselves (``b_1``, ``b_2``, ``g_2``, ``be``, ``Q``, ``n_evol``), as a constant shift at every redshift. The fiducial is the value at the mean survey redshift - tracer X's in a multi-tracer forecast, unless the parameter names one (``Xb_1``, ``Yb_1``).

**Per-tracer biases (for** ``per_bin_params`` **):**

- ``Xb_1``, ``Yb_1``, ``Xb_2``, ``Yb_2``, ``Xbe``, ``Ybe``, ``XQ``, ``YQ``, ``Xg_2``, ``Yg_2``

  Restricted to a single tracer (``X`` or ``Y``); the bare names (``b_1``, ``be``, …) modify both tracers together. Use these in ``per_bin_params`` for multi-tracer per-bin marginalisation - in the Fisher they are additive derivatives wrt the bias itself (not its amplitude), in the sampler they become per-bin multiplicative amplitudes (``Xb_1_0``, ``YQ_1``, …).

.. _available-terms:

Kernels and Terms
~~~~~~~~~~~~~~~~~

``get_fish``, ``get_cumulative_fish``, ``best_fit_bias`` and ``sampler`` take the signal as:

- ``kernels`` - the signal of both spectra, default ``['N']``. ``[]`` for none.
- ``bk_kernels`` - the bispectrum's, defaulting to the local ones of ``kernels`` (so ``'I'`` is left out, with a log message). ``[]`` for none.
- ``terms`` - analytic contributions summed onto the kernels, mainly the wide-separation ones the kernels do not have: ``WS`` with the Newtonian kernels, and ``WSGR`` (``WS + WAGR + RRGR``) once ``'LP'`` is in, which adds their mixing with the relativistic effects. ``bk_terms`` defaults to ``terms``.

An analytic term that duplicates an active kernel - ``NPP`` with ``'N'``, ``GR1``/``GR2`` with ``'LP'``, an integrated term with an integrated kernel, ``Loc`` with ``'Loc'`` - raises an error rather than counting it twice. For an analytic-only signal pass ``kernels=[]`` (or ``bk_kernels=[]`` for the bispectrum alone).

``terms`` can be passed as a single string (e.g. ``terms='WSGR'``) or a list (e.g. ``terms=['WS', 'WAGR', 'RRGR']``, the same thing). The contribution catalogs are kept with their modules:

- :ref:`Power spectrum contributions <pk-terms>`, including local and integrated composites.
- :ref:`Bispectrum contributions <bk-terms>`, including the wide-separation and local relativistic terms.

The two modules do not export identical names. Use ``bk_terms`` to select the bispectrum model separately when needed. Composites such as ``Full`` contain corrections, not a complete signal including ``NPP`` and PNG; their definitions are given in the catalogs.

.. code-block:: python

    from cosmo_wap.forecast import FullForecast

    forecast = FullForecast(cosmo_funcs, kmax_func=0.1, N_bins=4)

    # Kaiser + local PNG in both spectra
    fisher = forecast.get_fish(["fNL", "A_b_1"], kernels=["N", "Loc"], pkln=[0, 2], bkln=[0])

    # relativistic effects too - the bispectrum takes ['N', 'LP', 'Loc'], as 'I' has to be
    # named in bk_kernels - and the shift in fNL from neglecting the wide-separation terms
    fisher = forecast.get_fish(
        ["fNL"],
        kernels=["N", "LP", "I", "Loc"],
        bias_list="WSGR",
        pkln=[0, 2],
        bkln=[0, 1, 2],
    )
    print(fisher.bias[-1]["fNL"])

    # in an MCMC model, with the analytic bispectrum (e.g. with the compiled kernels and tables -
    # see Performance)
    sampler = forecast.sampler(
        ["fNL"],
        kernels=["N", "LP", "I", "Loc"],
        terms="WSGR",
        bk_kernels=[],
        bk_terms=["NPP", "GR1", "GR2", "Loc", "WSGR"],
        pkln=[0, 2],
        bkln=[0, 1, 2],
    )

In a Fisher matrix the analytic terms only enter through the parameter derivatives, and the wide-separation terms do not depend on :math:`f_{\rm NL}`, so for :math:`\sigma(f_{\rm NL})` they barely matter - what they matter for is the systematic shift from leaving them out (``bias_list``, see :doc:`bfb`), and the model in an MCMC.

The integrated kernels enter the bispectrum when named in ``bk_kernels``, e.g. for the shift in :math:`f_{\rm NL}` from neglecting them in both spectra:

.. code-block:: python

    kernels = ["N", "LP", "Loc", "I"]
    fisher = forecast.get_fish(["fNL"], kernels=kernels, bk_kernels=kernels, bias_list="I", pkln=[0, 2], bkln=[0, 1, 2])

They take minutes rather than seconds, so only the derivative with respect to their own amplitude (here ``'I'``) includes them: every other bispectrum derivative is of the local kernels, where the power spectrum's are of all of them. The ``Sampler`` and ``radial_window=True`` raise with them. The bispectrum's ``'I'`` is incomplete, and without a radial window too large on large scales - see :ref:`bk-kernels` before quoting a shift.

The covariance does not follow ``kernels``: it takes its own ``cov_terms`` (default ``['N']`` plus shot noise) - see :doc:`covariance`. Kernel names can also be forecast parameters, as spectrum amplitudes - see :ref:`kernel-amplitudes`. What the kernels and the analytic terms each cover, and how closely they agree, is in :doc:`signal`.

Multi-Tracer Forecasting
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    # Bright-faint split for multi-tracer
    survey = cw.SurveyParams.Euclid(cosmo)
    bright, faint = survey.BF_split(5e-16)
    cosmo_funcs_mt = cw.ClassWAP(cosmo, [bright, faint])

    forecast_mt = FullForecast(cosmo_funcs_mt, kmax_func=0.15, N_bins=4)

    # Multi-tracer Fisher (accounts for cross-correlations)
    fisher_mt = forecast_mt.get_fish(
        ["fNL_loc", "A_b_1", "A_Q", "A_be"],
        kernels=["N", "Loc", "LP", "I"],
        pkln=[0, 2]
    )

.. _per-bin-marginalisation:

Per-Bin Marginalisation
~~~~~~~~~~~~~~~~~~~~~~~

Some nuisance parameters (typically galaxy bias) are not shared between redshift bins - each bin has its own independent value. ``get_fish`` handles this via the ``per_bin_params`` argument, which expands the named parameters internally to one copy per bin and marginalises them out of the global Fisher.

**Block structure.** Calling ``get_fish`` with ``per_bin_params=["b_1"]`` builds an extended Fisher matrix with a natural block structure: a dense global block ``F_AA``, block-diagonal per-bin blocks ``F_BB[k]`` (zero between different bins by construction), and cross blocks ``F_AB[k]``:

.. math::

   F = \begin{pmatrix} F_{AA} & F_{AB}^{0} & F_{AB}^{1} & \cdots \\
                       F_{AB}^{0\,T} & F_{BB}^{0} & 0 & \cdots \\
                       F_{AB}^{1\,T} & 0 & F_{BB}^{1} & \cdots \\
                       \vdots & \vdots & \vdots & \ddots \end{pmatrix}

**Two paths, same maths:**

- **Schur complement** (default, ``marginalize_per_bin=True``): marginalises the per-bin block analytically,

  .. math::

     F_{AA}^{\mathrm{marg}} = F_{AA} - \sum_k F_{AB}^{k}\,(F_{BB}^{k})^{-1}\,(F_{AB}^{k})^{T}

  and returns an ``(N_A × N_A)`` ``FisherMat`` on just the global parameters. Each bin's block of the inverse is stored as a byproduct for nuisance diagnostics (see :py:meth:`forecast.FisherMat.get_per_bin_error`).

- **Full matrix** (``marginalize_per_bin=False``): builds the full ``(N_A + N_B × N_bins)`` block matrix, with expanded parameter names like ``b_1[0], b_1[1], ...``. Useful for inspecting cross-bin correlations.

Both paths give mathematically identical global-parameter errors; Schur is faster and numerically more stable, so is preferred unless you specifically need to inspect the full matrix.

**Priors that couple bins.** A prior on the per-bin parameters (``bias_prior``, the ``delta_b`` prior) is added to the per-bin block. ``SelectionPrior``, ``ConstantBiasPrior`` and the ``delta_b`` prior act bin by bin and keep it block diagonal; ``LFBiasPrior`` and ``GPBiasPrior`` (see :doc:`luminosityfuncs`) correlate the selection functions across redshift and fill in the blocks between bins. The Schur complement is then over the whole per-bin block at once, :math:`F_{AA} - F_{AB} F_{BB}^{-1} F_{AB}^T` with :math:`F_{AB} = (F_{AB}^0, F_{AB}^1, \ldots)`, which is the sum above when :math:`F_{BB}` is block diagonal.

``bias_list`` shifts are reported for the global parameters only. The marginalised ``.bias`` marginalises the per-bin nuisance params in the same way as the Fisher matrix, while ``.conditional_bias`` holds them fixed - see :doc:`bfb`.

.. code-block:: python

    # fNL marginalised over independent per-bin b_1
    fish = forecast.get_fish(
        param_list=["fNL", "n_s"],
        per_bin_params=["b_1"],
        kernels=["N", "Loc"],
        pkln=[0, 2],
    )
    print(fish.get_error("fNL"))
    print(fish.get_per_bin_error("b_1"))   # array length N_bins

    # Same calculation, full matrix kept for inspection
    fish_full = forecast.get_fish(
        param_list=["fNL", "n_s"],
        per_bin_params=["b_1"],
        kernels=["N", "Loc"],
        pkln=[0, 2],
        marginalize_per_bin=False,
    )
    print(fish_full.param_list)            # ['fNL', 'n_s', 'b_1[0]', 'b_1[1]', ...]
    print(fish_full.get_error("b_1[3]"))   # marginalised error on b_1 in bin 3
    print(fish_full.get_per_bin_error("b_1"))  # same but as array

Cumulative constraints
^^^^^^^^^^^^^^^^^^^^^^

To see how the constraint on a global parameter tightens as redshift bins are added,
:py:meth:`forecast.FullForecast.get_cumulative_fish` returns one ``FisherMat`` per cumulative cut:
entry ``k`` uses bins ``0..k`` (ascending redshift), with ``per_bin_params`` marginalised out
within each bin. The final entry is identical to ``get_fish(..., marginalize_per_bin=True)``.
This is exact and cheap - the Schur-marginalised Fisher is additive over bins, so the per-bin
blocks are simply accumulated rather than summed in one go.

.. code-block:: python

    # cumulative sigma(fNL) marginalised over independent per-bin bias
    fishers = forecast.get_cumulative_fish(
        "fNL",
        per_bin_params=["b_1"],
        kernels=["N", "Loc"],
        pkln=[0, 2],
    )

    sigma_fNL = [f.get_error("fNL") for f in fishers]  # length N_bins, non-increasing
    plt.plot(forecast.z_bins[:, 1], sigma_fNL)         # constraint vs max redshift

.. _ssc-nuisance:

Super-sample covariance
^^^^^^^^^^^^^^^^^^^^^^^

Super-sample covariance, from modes larger than the bin, can be included as a per-bin nuisance
parameter: ``'delta_b'`` in ``per_bin_params`` is the linear density contrast averaged over the bin.
Its Gaussian prior :math:`1/\sigma_b^2` is added automatically (``FullForecast.build_ssc_prior``),
so marginalising it is the same as adding :math:`\sigma_b^2\, r r^\dagger` to the power spectrum
covariance, with :math:`r = \partial P_\ell/\partial\delta_b`.

- :math:`\sigma_b^2` (``Forecast.sigma_b2``) is the variance of :math:`\delta_b` over the bin's
  shell times a polar cap of ``f_sky`` - exact to :math:`\ell = 100`, Limber above.
- The response (``PkForecast.ssc_response``) is the squeezed-bispectrum beat coupling plus the local
  average of the FKP estimator, :math:`-((b_1^X + b_1^Y)/2 + f/3)P` (Wadekar & Scoccimarro 2020,
  eqs 61 and 76). Newtonian, and isotropic in the soft mode (no tidal SSC).
- The bispectrum's response is left out - its SSC is an order below the power spectrum's.
- Fisher only (``get_fish``, ``get_cumulative_fish``); the ``Sampler`` does not support it.

.. code-block:: python

    fish = forecast.get_fish(
        ["fNL"], per_bin_params=["b_1", "delta_b"], kernels=["N", "Loc"], pkln=[0, 2]
    )

.. _kernel-amplitudes:

Numerical kernel amplitudes
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass a configured numerical kernel name in ``param_list`` to forecast its spectrum
amplitude. For a kernel ``q`` and the configured kernel list ``K``, the template is
``T_q = signal(K) - signal(K without q)``. It includes all cross terms involving
that kernel. The amplitude is fiducially one, its Fisher derivative is ``T_q``,
and the sampler evaluates ``signal_fid + (A_q - 1) * T_q``.

.. code-block:: python

    # One amplitude for the numerical local-GR contribution to the bispectrum
    fish = forecast.get_fish(
        ["LP"], kernels=["N", "LP"], bkln=[0, 1, 2, 3]
    )
    print(fish.get_error("LP"))

    # Separate local and integrated amplitudes in the power spectrum
    fish = forecast.get_fish(
        ["LP", "I"], kernels=["N", "LP", "I"], pkln=[0, 2]
    )

    # One shared amplitude multiplying the sum of the two templates
    sampler = forecast.sampler(
        [["LP", "I"]], kernels=["N", "LP", "I"], pkln=[0, 2]
    )
    # The sampled parameter name is LP_I, with fiducial value 1.

A nested parameter list sums the individual templates, as for analytic term
amplitudes. Thus ``["LP", "I"]`` inside a single parameter means ``T_LP + T_I``,
not removing both kernels at once: a cross term shared by those templates enters
both. Analytic and numerical template names may also be combined in one parameter.

Kernel names must appear explicitly in the configured kernel list; to vary ``L``
separately, list ``L`` rather than the combined ``I`` kernel. An active numerical
kernel takes precedence over an analytic term with the same name, such as ``Loc``.
Otherwise the existing analytic meaning is retained. A kernel absent from one
probe contributes zero to that probe, so a joint forecast with
``kernels=["N", "LP", "I"]`` (``bk_kernels`` then defaults to ``["N", "LP"]``) can
still forecast ``I``. In a Fisher forecast ``I`` can also be named in ``bk_kernels``
(see :ref:`available-terms`).

``terms`` and ``bk_terms`` add analytic contributions to the numerical signal
(none by default). The templates share numerical signal
evaluations. Sampler steps that change only spectrum amplitudes reuse the cached
templates; changing cosmology, bias or ``fNL`` rebuilds them.

For ``kernels=['N', 'LP']``, the ``LP`` template agrees with ``GR1 + GR2`` through
second order in :math:`\mathcal{H}/k`. The numerical result also retains higher-order
products of the implemented kernels, so the complete templates need not be identical.
This leading-order agreement holds with FoG applied inside the angular projection.

.. _forecast-fog:

FoG damping with numerical kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pass ``sigma`` to ``get_fish``, ``sampler`` or the SNR methods. It is a fixed dispersion
in :math:`h^{-1}\mathrm{Mpc}`, with ``None`` or zero giving the undamped model. It is per
galaxy field - each field is damped by :math:`\exp[-\tfrac12(k\mu\sigma)^2]` - so one
``sigma`` means the same in the power spectrum (two fields) and the bispectrum (three):

.. math::

    D_P = \exp\!\left[-(k\mu\sigma)^2\right], \qquad
    D_B = \exp\!\left[-\tfrac12\sigma^2\sum_{i=1}^3(k_i\mu_i)^2\right].

(Before this convention the power spectrum took :math:`\exp[-\tfrac12(k\mu\sigma)^2]` - a
power spectrum ``sigma`` from then is :math:`\sqrt2` times today's.) The analytic closed-form
power spectrum multipoles are evaluated at :math:`\sqrt2\sigma` to match, but lose precision as
:math:`k\sigma \to 0` - prefer the numerical kernels for damped forecasts.

To marginalise over the damping, add ``A_sigma`` to the parameters: :math:`\sigma \to
A_\sigma\sigma`, fiducial 1, with ``sigma`` the fiducial dispersion (required). The covariance
stays at the fiducial ``sigma``. The sampler's default prior is flat on :math:`[0, 4]`.

Damping acts before multipole projection, including both sides of the subtraction
that defines a kernel-amplitude template. Covariances damp clustering spectra before
adding shot noise; this also applies to the shared power spectra in the non-Gaussian
Bk and joint Pk--Bk covariance. The sampler uses the same ``sigma`` for mock data,
theory, likelihood covariance and its Fisher proposal, and preserves it on save/load.

.. code-block:: python

    options = dict(
        kernels=['N', 'LP'], pkln=[0, 2], bkln=[0, 1, 2, 3],
        sigma=8.0,
    )
    fish = forecast.get_fish(['LP'], **options)
    sampler = forecast.sampler(['LP'], **options)

PNG Forecasting
~~~~~~~~~~~~~~~

.. code-block:: python

    # Include local PNG contribution
    fisher_png = forecast.get_fish(
        ["fNL_loc", "A_b_1", "A_Q", "A_be"],
        kernels=["N", "Loc", "LP", "I"],
        pkln=[0, 2],
        bkln=[0]
    )

    print(f"sigma(fNL_loc) = {fisher_png.get_error('fNL_loc'):.2f}")

    # several shapes at once, which keeps the cross term between them - Eq and Orth need compute_bias=True
    cosmo_funcs_png = cw.ClassWAP(cosmo, cw.SurveyParams.Euclid(cosmo), compute_bias=True)
    forecast_png = FullForecast(cosmo_funcs_png, kmax_func=0.1, N_bins=4)
    fisher = forecast_png.get_fish(
        ["fNL_eq", "fNL_orth"],
        kernels=["N", "LP", "I", "Eq", "Orth"],
        pkln=[0, 2],
    )

.. _mcmc-sampling:

MCMC Sampling
~~~~~~~~~~~~~

.. note::

   For sampling over cosmology we recommend using the CosmoPower extension. See :doc:`install` for setup instructions.

.. code-block:: python

    # Create sampler (requires CosmoPower)
    sampler = forecast.sampler(
        ["A_s", "n_s", "h"],
        pkln=[0, 2],
        R_stop=0.01,  # Convergence criterion
        planck_prior=True  # CMB prior; "bao" selects CMB + BAO
    )

    # Run MCMC
    sampler.run()

    # Plot posteriors
    sampler.corner_plot(truth=True)

Some things to know about the sampler:

- **Proposal covariance.** By default (``fisher_covmat=True``) the proposal is seeded with the
  inverse-Fisher covariance, so the chains start with the correct degenerate correlation
  structure rather than a diagonal guess. This greatly reduces stuck chains for tightly
  constrained, strongly degenerate posteriors. With ``planck_prior=True`` the Planck prior is
  also added to this Fisher so the proposal matches the constrained posterior. The proposal
  covers global and per-bin nuisance parameters jointly. Parameters outside this Fisher use
  their proposal widths; if no usable Fisher covariance can be built, the proposal falls back
  to widths.
- **Planck prior.** ``planck_prior=True`` adds a Gaussian Planck 2018 CMB-only prior on the
  sampled cosmology (see ``FisherMat.add_planck_prior``); ``planck_prior="bao"`` uses CMB + BAO.
- **Priors.** Every parameter has a default prior, flat for the cosmology. ``priors`` overrides them:
  ``priors={"A_b_1": (1.0, 0.01)}`` is a Gaussian (mean, width), and anything else is passed to
  cobaya as it is.
- **Dark energy.** The flat priors on ``w0`` (-3 to 1) and ``wa`` (-3 to 2) are cut to
  :math:`w_0 + w_a < 0`, as CLASS rejects the rest - a cosmology CLASS cannot compute gets zero
  likelihood. The emulator is :math:`\Lambda`\ CDM only, so these need CLASS.
- **Global biases are sampled as amplitudes**, e.g. ``A_b_1`` rather than ``b_1``.
- **Per-bin nuisance parameters.** ``per_bin_params=['b_1']`` marginalises over an independent
  ``b_1`` amplitude in each redshift bin (expanded to ``b_1_0``, ``b_1_1``, ...). The proposal
  covmat covers these jointly with the global parameters, so they start from their Fisher scales
  and correlations rather than the flat ``per_bin_bounds`` widths. The global block is the Schur
  complement either way. For multi-tracer runs the tracer-prefixed names (``Xb_1``, ``YQ``, ...)
  sample an independent amplitude per bin for that tracer only.
- **Q and be only bite through a kernel or term that uses them.** A per-bin ``Q``/``be`` amplitude
  constrains nothing unless one that depends on it (e.g. ``'LP'``) is in the signal.
- **HOD biases stay at the fiducial cosmology.** With ``compute_bias=True`` the HOD-derived biases
  (``b_2``, PNG ``b_01``/``b_11``) are not refit at each sampled cosmology, matching the Fisher;
  pass ``refit_HOD=True`` to refit them (about twice the cost per cosmology step).
- **Fitting the wrong model.** ``data_cosmo_funcs`` swaps only the mock data - see
  :ref:`wrong-model-data` below.
- **Long runs.** Raising ``max_tries`` (e.g. ``max_tries=10000``) prevents a transient stuck
  chain from tearing down an MPI run.

.. _wrong-model-data:

Mock data from a different model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default the sampler's mock data vector is the fiducial signal of the model it fits, so the
posterior is centred on the fiducial values. Passing ``data_cosmo_funcs`` builds the data from
another ``ClassWAP`` instead, with the same binning, k-cuts, terms and kernels, while the theory,
covariance and priors (including ``bias_prior``) stay on the forecast's ``cosmo_funcs``. The
offset of the posterior from the fiducial is then the systematic shift from fitting the wrong
model. For example, fitting with the Model 3 H-alpha luminosity function to data whose ``Q``
and ``be`` come from Model 1:

.. code-block:: python

    survey = cw.SurveyParams.Euclid(cosmo)  # Model 3 - the model we fit with
    cosmo_funcs = cw.ClassWAP(cosmo, survey)
    forecast = FullForecast(cosmo_funcs, kmax_func=0.15, N_bins=5)

    # copy so every other bias (n_g, b_1, b_2, PNG) is unchanged, then swap only Q and be
    m1 = cw.SurveyParams.Euclid(cosmo, model3=False, cut=survey.cut)
    data_survey = survey.update(Q=m1.Q, be=m1.be)
    data_cosmo_funcs = cw.ClassWAP(cosmo, data_survey)

    sampler = forecast.sampler(
        ["fNL_loc", "A_b_1"],
        per_bin_params=["Q", "be"],
        kernels=["N", "Loc", "LP", "I"],  # Q and be enter through LP and the lensing in I
        pkln=[0, 2],
        bias_prior=True,
        data_cosmo_funcs=data_cosmo_funcs,
    )

Run the same sampler without ``data_cosmo_funcs`` as the correct-model baseline. ``save()``
stores the data vector, so a loaded sampler keeps the swapped data.

.. _fast-slow-dragging:

Fast/slow dragging
^^^^^^^^^^^^^^^^^^

With ``drag=True`` (default) the sampler uses cobaya's fast/slow dragging
(Neal 2005, arXiv:math/0502099; Lewis 2013, arXiv:1304.4473). Parameters are split into a
slow block - cosmological parameters, which rebuild the ``ClassWAP`` cosmology each step  -
and a fast block of all other sampled parameters (e.g. ``fNL``, bias and per-bin amplitudes).
Many cheap fast steps are interpolated ("dragged") between each expensive cosmology
evaluation, improving mixing of the fast directions. The cosmology is cached and reused across the fast steps,
and the fast-block oversampling factor is set from the measured slow/fast cost ratio at the
start of ``run()`` (dragging is skipped when the ratio is below 2). Set ``drag=False`` to
sample all parameters in a single block.

FisherMat
---------

.. py:class:: forecast.FisherMat

   Stores Fisher matrix results.

   **Attributes:**

   - **fisher_matrix**: Fisher information matrix (numpy array)
   - **covariance**: Inverse Fisher (parameter covariance)
   - **errors**: 1-sigma marginalised errors
   - **correlation**: Correlation matrix
   - **param_list**: Parameter names
   - **bias**: Best-fit bias values (if computed)
   - **per_bin_cov**: Per-bin nuisance covariance stack, shape ``(N_bins, N_B, N_B)`` - each bin's block of the inverse per-bin block. Set by the Schur path of :py:meth:`forecast.FullForecast.get_fish` when ``per_bin_params`` is provided; otherwise ``None``.
   - **per_bin_param_list**: Base names of per-bin parameters (e.g. ``['b_1']``). Set on both Schur and full-matrix paths when ``per_bin_params`` is provided.

   **Methods:**

   .. method:: get_error(param)

      Get 1-sigma error for parameter.

   .. method:: get_per_bin_error(param)

      Return array of per-bin 1-sigma errors for a per-bin parameter, shape ``(N_bins,)``. Behaviour depends on how the Fisher matrix was built:

      - Schur path (``marginalize_per_bin=True``): returns ``sqrt(diag(inv(F_BB[k])))``, i.e. errors **conditional on global params held fixed** at their fiducial values. Intended as a diagnostic for nuisance constraints only.
      - Full-matrix path (``marginalize_per_bin=False``): returns fully-marginalised errors read from the inverted full Fisher.

   .. method:: reduce(params)

      Extract marginalised covariance submatrix for a subset of parameters.

      :param list params: Subset of ``param_list`` to keep.
      :return: Reduced covariance matrix (numpy array).

   .. method:: to_S8()

      Rotate Fisher from :math:`(\sigma_8, \Omega_m, \ldots)` to :math:`(S_8, \Omega_m, \ldots)` via :math:`F' = J^\top F\,J`, evaluated at the fiducial cosmology. Requires both ``sigma8`` and ``Omega_m`` in ``param_list``; other parameters get identity rows/columns in :math:`J`. Returns a new ``FisherMat`` with ``sigma8`` replaced by ``S8``.

   .. method:: add_planck_prior(bao=False)

      Return a new ``FisherMat`` with Planck 2018 constraints added as a Gaussian prior,
      :math:`F' = F + C_{\rm Planck}^{-1}`. Only the parameters present in both
      ``param_list`` and the Planck set ``{Omega_m, Omega_b, Omega_cdm, h, A_s, n_s, sigma8}``
      are affected; all others are unchanged. ``ln_A_s`` is accepted in place of ``A_s``
      (the prior is built in the matching amplitude's units). Planck parameters not in
      ``param_list`` are marginalised over. Returns ``self`` unchanged if none overlap.

      The covariance is taken directly from the Planck chains in the sampled basis, so the
      :math:`\Omega_m`-:math:`h` degeneracy is kept. By default it is CMB only
      (``plikHM_TTTEEE_lowl_lowE_lensing``), which avoids double counting the BAO information
      the galaxy survey itself measures; ``bao=True`` uses the ``_post_BAO`` chains instead.

   .. method:: get_correlation(param1, param2)

      Get correlation coefficient.

   .. method:: summary()

      Print formatted summary.

   .. method:: add_chain(c=None, bias_values=None, name=None, param_list=None)

      Add as chain to ChainConsumer for plotting. If ``param_list`` is provided,
      reduces the covariance to that subset of parameters.

   .. method:: plot_errors(relative=False, figsize=(8, 6))

      Plot parameter errors as bar chart. ``relative=True`` divides by the fiducial values and leaves out parameters whose fiducial is zero.

   .. method:: plot_1D(param, ci=0.68, ax=None, shade=True, color='royalblue')

      Plot 1D Gaussian posterior.

   .. method:: save(filename)

      Save to ``.npz`` file.

   .. classmethod:: load(filename, forecast)

      Load from file, supplying the ``FullForecast`` used to interpret the saved result.

Usage
~~~~~

.. code-block:: python

    fisher = forecast.get_fish(
        ["fNL_loc", "A_b_1", "A_Q", "A_be"],
        kernels=["N", "Loc", "LP", "I"],
        pkln=[0, 2]
    )

    fisher.summary()
    print(fisher.get_error("fNL_loc"))
    print(fisher.get_correlation("fNL_loc", "A_b_1"))

    # Add Planck CMB prior to a forecast containing cosmological parameters
    fisher_cosmo = forecast.get_fish(["A_s", "n_s"], pkln=[0, 2])
    fisher_planck = fisher_cosmo.add_planck_prior()
    print(fisher_planck.get_error("A_s"))
    fisher_planck_bao = fisher_cosmo.add_planck_prior(bao=True)  # CMB + BAO

    # Plot with ChainConsumer
    c = fisher.add_chain(name="Pk only")

    # Plot a reduced subset of parameters alongside the full set
    c = fisher.add_chain(c=c, param_list=["fNL_loc", "A_b_1"], name="reduced")
    fig, c = fisher.corner_plot(c=c)

FisherList
----------

.. py:class:: forecast.FisherList

   Fisher matrices over a grid of settings (e.g., flux cuts and splits, or kmax) - mainly for plotting how the errors move.

   Created via ``FullForecast.get_fish_list(param_list, grid, survey_func=None, forecast_kwargs=None, verbose=True, **kwargs)``:

   - **grid**: ``{axis name: values}`` - one axis of the result per key, in order. Axes named after a ``FullForecast`` argument (``kmax_func``, ``N_bins``, ...) or a ``get_fish`` argument (``kernels``, ``pkln``, ...) are passed there; any other axis goes to ``survey_func``.
   - **survey_func**: ``survey_func(cosmo, **point)`` returns the survey (or list of surveys) at that point, or ``None`` to skip it. The ``ClassWAP`` is reused with ``update_survey`` - only the survey moves.
   - **forecast_kwargs**: override the per-point ``FullForecast`` settings, which otherwise follow the calling forecast (``kmax_func``, ``N_bins``, ``all_m``, ``cov_ng``, ...).
   - remaining kwargs go to ``get_fish`` at every point.

   **Methods:**

   - ``fl[i, j]`` / ``fl.at(cut=..., split=...)``: ``FisherMat`` by index or by value (``None`` where skipped); leave axes out of ``at`` to get the array along them
   - ``get_error(param)``: marginalised errors shaped like the grid, NaN where skipped
   - ``best(param)``: grid point with the smallest error
   - ``map(func)``: apply ``func`` to every ``FisherMat``, e.g. ``fl.map(lambda f: f.add_planck_prior())``
   - ``plot(param, fixed=None, labels=None, smooth=True, save=None, ...)``: line for a 1D grid, heatmap for 2D (rows the first axis). ``fixed={axis: value}`` slices bigger grids; ``smooth`` interpolates along the columns. Returns ``fig, ax``.

   .. code-block:: python

      cuts = [2e-16, 3e-16]
      splits = [4e-16, 6e-16]

      def bf_split(cosmo, cut, split):
          if split <= cut:  # no bright sample
              return None
          return cw.SurveyParams.Euclid(cosmo, cut=cut).BF_split(split)

      fl = forecast.get_fish_list(
          ["fNL"], grid={"cut": cuts, "split": splits}, survey_func=bf_split,
          kernels=["N", "Loc", "LP", "I"], pkln=[0, 2], stencil=3,
      )
      fig, ax = fl.plot(labels={"cut": r"Flux cut, $F_c$", "split": r"Splitting flux, $F_s$"})

      # anything FullForecast or get_fish takes can be an axis - no survey_func needed
      fl_k = forecast.get_fish_list(["fNL"], grid={"kmax_func": [0.1, 0.15, 0.2]}, kernels=["N", "Loc", "LP", "I"], pkln=[0, 2])

PkForecast / BkForecast
-----------------------

.. py:class:: forecast.PkForecast
.. py:class:: forecast.BkForecast

   Single-bin forecast classes. Usually accessed via ``FullForecast.get_pk_bin()`` / ``get_bk_bin()``.

   **Methods:**

   .. method:: get_data_vector(terms, ln, param=None, kernels=None, mu_grid=None)

      Get data vector (or derivative w.r.t. param). ``kernels`` are summed onto ``terms``, as in ``get_fish`` - but here neither has a default (``None`` for none).

   .. method:: get_cov_mat(ln, sigma=None)

      Get covariance matrix.

   .. method:: get_inv_cov(ln, sigma=None, pinv_rtol=1e-10)

      Inverse covariance, to use with ``core.contract``. For ``BkForecast`` with ``cov_ng`` this is a ``WoodburyInvCov`` including the non-Gaussian terms (see :ref:`cov-ng`).

   .. method:: BkForecast.multipoles(ln)

      The bispectrum multipoles used: ``ln`` as it is, or every ``(l, m)`` with ``m = 0..l`` when ``all_m`` is set.

   .. method:: SNR(term, ln, param=None)

      Compute squared SNR. See :doc:`snr` for the return convention.

Sampler
-------

.. py:class:: forecast.Sampler

   MCMC sampler using cobaya. Created via ``FullForecast.sampler()``.
   CosmoPower is recommended when sampling cosmology. See :ref:`mcmc-sampling` for setup, priors and a complete usage example.

   **Methods:**

   .. method:: run()

      Run MCMC chains.

   .. method:: add_chain(c=None, name=None, bins=12, param_list=None)

      Add MCMC samples as a chain to ChainConsumer. If ``param_list`` is provided,
      only includes that subset of parameters.

   .. method:: plot(extents=None, truth=True)

      Plot posteriors with ChainConsumer.

   .. method:: save(filename)

      Save sampler state, including samples, data and configuration, to file.
