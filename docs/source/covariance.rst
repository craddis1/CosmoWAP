Covariance
==========

CosmoWAP computes the Gaussian covariance of (multi-tracer) power spectrum and bispectrum multipoles, which are used in the forecasting modules. The leading non-Gaussian bispectrum terms and the power spectrum-bispectrum cross-covariance can be added on top - see :ref:`cov-ng`.

The covariance pipeline uses **numerical** :math:`\mu` **integration**: the full :math:`P(k,\mu)` is constructed from the ``numeric_mu`` field kernels (via ``numeric_mu.pk.get_mu_sym``), then projected onto multipole covariances via Gauss-Legendre quadrature. The supported kernels cover Newtonian, local relativistic, PNG and integrated effects; they do not supply the analytic wide-separation expansion. Integrated contributions particularly benefit from this fast path.

Power Spectrum Covariance
-------------------------

For full details see Appendix B of `arXiv:2511.09466 <https://arxiv.org/abs/2511.09466>`_. Briefly:

The Gaussian covariance of the power spectrum multipoles is:

.. math::

   C[P^{ab}_{\ell_1}, P^{cd}_{\ell_2}](k) = \frac{(2\ell_1+1)(2\ell_2+1)}{N_k} \int \frac{d\Omega_k}{4\pi}\, \mathcal{L}_{\ell_1}(\mu) \left[ \mathcal{L}_{\ell_2}(\mu)\, \tilde{P}^{ac}(k,\mu)\, \tilde{P}^{bd*}(k,\mu) + \mathcal{L}_{\ell_2}(-\mu)\, \tilde{P}^{ad}(k,\mu)\, \tilde{P}^{bc*}(k,\mu) \right]

where :math:`\tilde{P}^{ab}(\mathbf{k},\mathbf{d}) = P^{ab}_{\rm loc}(\mathbf{k},\mathbf{d}) + \frac{\delta^K_{a,b}}{n_a}` includes shot noise and the indices :math:`a,b,c,d` label tracer populations.

This is the thin-shell form. ``PkForecast.get_cov_mat`` averages it over the modes of each shell instead: on Gauss-Legendre nodes :math:`q = k(1+x)` across the shell width (weights :math:`q^2`, :math:`P` at each node), over the exact mode count :math:`N_k = 4\pi k^2\Delta k\,S_2/k_f^3` with :math:`S_2 = 1 + (\Delta k/k)^2/12`. The nodes are those of ``BBCovBk`` (``n_delta``, with :math:`P` on the bin centre for ``bin_avg='centre'``), so this is the same :math:`C_{PP}` the joint power spectrum-bispectrum covariance needs (below). The thin-shell bin centre would be 2-8% off on the first three shells.

By default, ``cov_terms`` contains field-kernel names such as ``'N'``, ``'LP'`` and ``'I'``, rather than analytic contribution names such as ``'NPP'`` or ``'IntNPP'``. The kernels are summed on each field before constructing :math:`P(k,\mu)`, so their cross terms are included. ``cov_terms=None`` in a forecast selects ``['N']`` plus shot noise. The :math:`\mu` integral is then performed via Gauss-Legendre quadrature with ``n_mu`` nodes.

For example, ``forecast.get_fish(['fNL'], kernels=['N', 'Loc'], pkln=[0, 2], cov_terms=['N', 'LP', 'I'])`` takes its signal from ``kernels`` and its covariance from ``cov_terms`` - the covariance does not follow ``kernels``. When constructing ``FullCovPk`` or ``FullCovBk`` directly with ``kernels=False``, ``cov_terms`` instead names analytic :math:`P(k,\mu)` contributions with a ``mu`` method, such as ``'NPP'``. This option does not make every analytic multipole expression available as a covariance input.

Bispectrum Covariance
---------------------

For full details see Section 4.1 of Addis, Clarkson & Karagiannis (2026), *Constraints and biases: impact of light-cone effects on power spectrum and bispectrum forecasts*, `arXiv:2611.26488 <https://arxiv.org/abs/2611.26488>`_.

The Gaussian covariance of the bispectrum spherical harmonic multipoles is, for a single tracer (see Addis et al. (2026) for the multi-tracer expression):

.. math::

   C[B_{\ell_1 m_1}, B_{\ell_2 m_2}](k_1, k_2, k_3) = \frac{1}{N_{\rm tri}} \int \frac{d\Omega_k}{4\pi}\, 4\pi\, Y^*_{\ell_1 m_1}(\hat{k})\, Y_{\ell_2 m_2}(\hat{k}) \, \tilde{P}(k_1,\mu_1)\, \tilde{P}(k_2,\mu_2)\, \tilde{P}(k_3,\mu_3)

where :math:`\mu_i = \hat{k} \cdot \hat{k}_i` and the integration is over the orientation of the triangle relative to the line of sight.

The same ``pk.get_mu_sym`` is used to build each of the three :math:`P(k_i, \mu_i)`, and the integration is **2D** over :math:`(\mu, \phi)` using Gauss-Legendre quadrature with ``n_mu`` and ``n_phi`` nodes respectively. The spherical harmonics :math:`Y_{\ell m}` replace the Legendre polynomials used in the power spectrum case. FoG damping is applied to each leg's power spectrum via :math:`e^{-(k_i \mu_i)^2 \sigma^2}` - ``sigma`` is per galaxy field, and a power spectrum has two (see :ref:`forecast-fog`).

With ``FullForecast(all_m=True)`` the :math:`m > 0` rows use :math:`{\rm Re}\,Y_{\ell m}` on both sides, each evaluated in the frame of its own triangle (:math:`z` along its :math:`k_1`, :math:`k_2` in the :math:`xz`-plane) - so on equal sides the relabelled Wick terms carry :math:`(-1)^m` from the :math:`k_2 \leftrightarrow k_3` swap.


Multi-Tracer Covariance
-----------------------

For Fisher forecasting, the full multi-tracer multipole covariance is needed. This is handled by ``FullCovPk`` and ``FullCovBk`` in the ``forecast`` module, which are called internally by ``FullForecast.get_fish()``.

FullCovPk
~~~~~~~~~

.. class:: forecast.covariances.FullCovPk(fc, cf_mat, cov_terms, sigma=None, n_mu=64, fast=False, nonlin=False, kernels=True)

   Multi-tracer power spectrum multipole covariance for a single redshift bin.

   :param fc: ``PkForecast`` instance
   :param list cf_mat: List of ``ClassWAP`` instances for each tracer combination
   :param list cov_terms: Field kernels to include (e.g. ``['N', 'LP', 'I']``); analytic Pk contribution names only with ``kernels=False``
   :param float sigma: FoG damping
   :param int n_mu: Number of Gauss-Legendre nodes for :math:`\mu` integration (default: 64)
   :param bool fast: Use symmetry to integrate over :math:`[0,1]` only. Only valid when every :math:`\ell` pair in ``ln`` has the same parity - a mixed pair cancels over :math:`[-1,1]` and this keeps the half-integral instead. Samples the same number of nodes either way, so it is no cheaper unless ``n_mu`` drops with it (default: False)
   :param bool nonlin: Use HALOFIT power spectra in covariance
   :param bool kernels: Work directly with ``numeric_mu`` kernels (default). If ``False``, use :math:`P(k, \mu)` expressions directly.

   .. method:: get_cov(ln, sigma=None)

      Compute the full covariance matrix for the given list of multipoles.

      :param list ln: Multipole orders (e.g. ``[0, 2, 4]``)
      :return: Array of shape ``(N_data, N_data, N_k)``

   .. method:: plot_cov(ln, kn=0, real=True, log=True, vmin=None, vmax=None, cmap='RdBu', lnrwidth=None, figsize=(10, 7), rotation=0, **kwargs)

      Colour grid of the covariance of the ``kn``-th k-bin, a row per multipole and tracer combination. ``real=False`` plots the imaginary part; ``lnrwidth`` keeps the sign, linear within that distance of zero. Returns the colourbar.

   For **single-tracer**, the data vector is :math:`\{P_{\ell_1}(k), P_{\ell_2}(k), \ldots\}` and the covariance has shape ``(len(ln), len(ln), N_k)``.

   For **multi-tracer** (bright/faint split), even multipoles have three tracer spectra (:math:`P^{BB}_\ell, P^{BF}_\ell, P^{FF}_\ell`) while odd multipoles have only the cross-spectrum (:math:`P^{BF}_\ell`). The covariance matrix accounts for all cross-correlations between tracer combinations and multipoles.

FullCovBk
~~~~~~~~~

.. class:: forecast.covariances.FullCovBk(fc, cf_mat, cov_terms, sigma=None, n_mu=64, n_phi=32, fast=False, nonlin=False, kernels=True)

   Multi-tracer bispectrum multipole covariance for a single redshift bin.

   :param fc: ``BkForecast`` instance
   :param list cf_mat: List of ``ClassWAP`` instances for each tracer combination
   :param list cov_terms: Terms to include
   :param float sigma: FoG damping
   :param int n_mu: Gauss-Legendre nodes for :math:`\mu` (default: 64)
   :param int n_phi: Gauss-Legendre nodes for :math:`\phi` (default: 32)
   :param bool fast: Use symmetry to halve the :math:`\mu` range. Same parity restriction as ``FullCovPk`` above (default: False)
   :param bool nonlin: Use HALOFIT power spectra
   :param bool kernels: Work directly with field kernels (default). If ``False``, use analytic angle-dependent Pk expressions for each of the three legs.

   .. method:: get_cov(ln)

      Compute the full covariance matrix.

      :param list ln: Multipole orders (e.g. ``[0]``)
      :return: Array of shape ``(N_data, N_data, N_tri)``

   .. method:: plot_cov(ln, kn=0, real=True, log=True, vmin=None, vmax=None, cmap='RdBu', lnrwidth=None, figsize=(10, 7), rotation=0, **kwargs)

      Colour grid of the covariance of the ``kn``-th triangle, a row per multipole and tracer combination. ``real=False`` plots the imaginary part; ``lnrwidth`` keeps the sign, linear within that distance of zero. Returns the colourbar.

   For **multi-tracer** bispectrum, the tracer combinations are :math:`B^{BBB}, B^{BBF}, B^{BFF}, B^{FFF}`, giving a ``(4*len(ln), 4*len(ln), N_tri)`` covariance matrix.

   It is evaluated on each bin's effective triangles and averaged back to the bins - see below.

.. _triangle-bins:

Triangle bins
~~~~~~~~~~~~~

A bispectrum bin holds every triangle with sides in its three :math:`k`-shells, and for thin bins these differ by a lot: when :math:`k_3 \sim \Delta k` they run from collinear to perpendicular. So the bin centre is a poor stand-in - for :math:`(i, i-1, 1)` bins it is the collinear maximum of the squeezed response, and the tree-level :math:`B_0` there is ~70% above the bin average (for :math:`(i, i, 1)` it is the perpendicular minimum, ~30% below). With ``FullForecast(bin_avg=True)`` (the default) the signal, its derivatives and the Gaussian covariance are evaluated on each bin's **effective triangle** instead - the mean longest, middle and shortest side over its closed triangles, weighted :math:`q_1q_2q_3` as their count (the sorted effective triangle of Oddo et al. 2020, eq. 3.8). Against the exact bin average this is within ~2-9% for :math:`B_0` and ~2% for :math:`\langle PPP\rangle`. The estimator sums every labelling of sides in the same shell, while the multipoles are taken about :math:`\mathbf{k}_1` (and :math:`\mathbf{k}_2` for :math:`m>0`), so isosceles bins are the mean over the two relabellings of their effective triangle and equilateral bins over all six. The mode counting (:math:`\beta`, ``V123``), the :math:`k`-shells and the equal-side permutation terms stay those of the bin. ``bin_avg=False`` evaluates everything on the bin centres.

The effective triangle is linear in the sides, which is not enough for the GR dipole: it peaks on collinear triangles, so on :math:`(i, i-1, 1)` bins the effective triangle's dipole is ~3x below the bin average, and on others such as :math:`(8, 8, 1)` 17-27% above (Euclid, :math:`1<z<1.2`, ``s_k=4``). Its total :math:`(S/N)^2` there matches the brute-force average only because these cancel. ``bin_avg='exact'`` evaluates the signal and its derivatives on :math:`n^3 = 64` Gauss-Legendre nodes a bin instead - two sides across their shells and the third across the part of its shell that closes, weighted :math:`q_1q_2q_3` - so it is the bin average itself, at ~64 times the cost of the signal; the numeric-:math:`\mu` kernels are evaluated in chunks of triangles to bound the memory. The Gaussian covariance keeps the effective triangle, and ``BBCovBk`` its own bin average. :math:`n=4` follows ``n_avg``; its convergence for the signal is not yet checked.

Each option is a function in ``cosmo_wap.forecast.triangle_bins`` from the bin centres to the triangles to evaluate and their weights (a ``TriangleSet``), and ``triangle_bins.OPTIONS`` says which the signal and the Gaussian covariance use, and how many nodes a side ``BBCovBk`` averages over - so another is a function and a row there, e.g. ``OPTIONS["exact6"] = (functools.partial(exact, n=6), effective, 4)``.

Caching
~~~~~~~

Both ``FullCovPk`` and ``FullCovBk`` precompute and cache :math:`P(k,\mu)` for all terms and tracer combinations during initialisation (``create_cache``). The :math:`\mu` integration for different multipole pairs then reuses these cached values, avoiding redundant evaluations of the power spectrum - this is the most expensive step, particularly when integrated effects are included.

Nonlinear Corrections
---------------------

Nonlinear corrections to the covariance can be included in two ways:

- **``nonlin=True`` in ``FullCovPk``/``FullCovBk``**: Replaces the linear :math:`P(k)` with the HALOFIT nonlinear power spectrum throughout the covariance.
- **``nonlin=True`` in ``bk.COV.cov()``**: Adds nonlinear correction following `Eq. 27 of 1610.06585 <https://arxiv.org/abs/1610.06585>`_, replacing the linear :math:`P(k_i)` with :math:`\Delta P(k_i) = P^{\rm NL}(k_i) - P^{\rm lin}(k_i)` for each triangle leg in turn.

.. _cov-ng:

Non-Gaussian Covariance
-----------------------

For full details see Section 4.2 of Addis et al. (2026), `arXiv:2611.26488 <https://arxiv.org/abs/2611.26488>`_.

The Gaussian bispectrum covariance typically overestimates the information content, particularly for squeezed configurations. Beyond the Gaussian (:math:`PPP`) term, the leading contributions to the bispectrum covariance are the :math:`BB` and :math:`PT` terms of the 6-point function, and in a joint analysis the power spectrum and bispectrum are correlated through the :math:`PB` term of the 5-point function. Unlike :math:`PPP`, which pairs every side of one triangle with a side of the other, these link the two estimators through a single **shared mode**, so they couple different triangle bins (and :math:`k`-bins) whenever they share a :math:`k`-shell. They are all evaluated in the plane-parallel constant-redshift limit.

Switch them on with ``cov_ng``:

.. code-block:: python

    forecast = FullForecast(cosmo_funcs, kmax_func=0.1, N_bins=4, cov_ng=True)

    # bk only: Gaussian + BB + PT
    fish_bk = forecast.get_fish(["fNL"], kernels=["N", "Loc"], bkln=[0, 1, 2, 3])

    # pk and bk together: also the pk-bk cross-covariance, so the joint (d_pk, d_bk) is inverted together
    fish = forecast.get_fish(["fNL"], kernels=["N", "Loc"], pkln=[0, 2], bkln=[0, 1, 2, 3])

``cov_ng`` is used by ``get_fish``, the SNR methods and the ``Sampler`` likelihood. ``ng_kwargs`` is passed on to ``BBCovBk`` (``n_mu``, ``n_psi``, ``n_delta``, ``n_avg``) - the defaults are converged. The power spectrum covariance itself stays Gaussian, and the connected 6- and 5-point (tetraspectrum) terms are neglected.

**BB + PT.** Each :math:`BB` pairing groups two fields of one triangle with one of the other, so the element is a product of two bispectra with the shared side at :math:`-\mathbf{k}` in one of them. Since :math:`B(-\mathbf{k}_1,-\mathbf{k}_2,-\mathbf{k}_3) = B^*(\mathbf{k}_1,\mathbf{k}_2,\mathbf{k}_3)` and :math:`\mathcal{L}_\ell(-\mu) = (-1)^\ell\mathcal{L}_\ell(\mu)`, :math:`BB` alone is indefinite: odd multipoles get a negative variance and their SNR increases spuriously. So it is always used together with :math:`PT`, which we take in its collapsed (squeezed) limit, :math:`P\,T \to \hat B \hat B'^*\,[1 + \delta^K/(nP)]` with the shared side at :math:`+\mathbf{k}` - separable, and used for all nine pairings. Together, per shared side,

.. math::

   C^{BB}+C^{PT} \simeq (2\ell_i+1)(2\ell_j+1)\frac{\delta^K_{k_1 q_1}}{N_{k_1}}\int\frac{\mathrm{d}\Omega}{4\pi}\int_0^{2\pi}\frac{\mathrm{d}\phi'}{2\pi}\,
   \mathcal{L}_{\ell_i}(\mu_1)\mathcal{L}_{\ell_j}(\mu_1)\,\hat B(\mathbf{k}_1,\mathbf{k}_2,\mathbf{k}_3)
   \Big[\Big(1+\frac{\delta^K}{nP(\mathbf{k}_1)}\Big)\hat B'(\mathbf{k}_1,\ldots) + (-1)^{\ell_j}\hat B'(-\mathbf{k}_1,\ldots)\Big]^* + 8\ \text{perms},

where :math:`N_k = 4\pi k^2\Delta k/k_f^3` is the number of modes in the shell. For the real-space monopole this recovers the usual :math:`C^{PT} \simeq C^{BB} = \hat B\hat B'/N_k` (Biagetti et al. 2022; Salvalaggio et al. 2024), while for odd multipoles of a real (Newtonian) bispectrum the clustering parts cancel - so the odd multipoles, which carry the leading local relativistic signal, are largely insensitive to these terms. For a single tracer :math:`BB + PT` is positive semi-definite by construction.

Some choices worth knowing:

- **Shot noise** follows the catalogue-subtracted estimators: galaxies coinciding within one triangle are subtracted, those across the two estimators kept. So :math:`\hat B^{abc} = B^{abc} + \delta^K_{ab}P^{ca}(k_3)/n_a + \delta^K_{ac}P^{ba}(k_2)/n_a`, with the shared side first, and no :math:`P(k_1)/n` or :math:`1/n^2` terms (Sugiyama et al. 2020).
- **Multi-tracer**: the tracers on the shared side are exchanged between the two triangles. For the clustering part we take this exchange in the squeezed limit, :math:`B^{dbc} \to (Z_1^d/Z_1^a)B^{abc}`, where the ratios cancel; the shot noise keeps the exact exchange. This breaks positive semi-definiteness slightly, so it is the total with the Gaussian part that must be (and is) positive definite.
- **Bin averaging**: :math:`BB` is quadratic in :math:`B`, so one effective triangle per bin underestimates it by 15-25% on squeezed bins - the exact bin average is used instead. On each node of the shared shell :math:`\hat B` is averaged over the bin's triangles with that side there: ``n_avg`` :math:`\times` ``n_avg`` (default 4) Gauss-Legendre nodes over the other two sides, each where it closes, weighted by the triangle count. Against 8 nodes the entries above 1% of the correlation are within ~1% (Euclid, :math:`1<z<1.2`, :math:`k_{\rm max}=0.1`, ``s_k=4``). On the bin centres (``n_avg=0``, the default with ``bin_avg=False``) the :math:`BB/C^{PPP}` of :math:`(i, i-1, 1)` bins is ~3.5x the bin average and of :math:`(i, i, 1)` ~0.5x. The covariance is fixed at the fiducial, so this costs only the setup.
- **Mode counting**: for (nearly) flattened triangle bins the closure condition cuts through the bin, so the number of a bin's triangles on a mode of the shared shell varies across its width. Biagetti et al. (2022, sec. 2.3 and App. A) stress this - counting flattened and open bins as if every mode closed is off by O(1) - and integrate exactly over the overlap of the two closure regions on the shared shell. ``n_delta`` (default 3) does the same numerically, with Gauss-Legendre nodes across the shell and each side weighted by its closure fraction there; ``n_delta=1`` takes the bin-averaged closure, as the Gaussian ``V123``, and is off by up to ~25% for flattened pairs, while 3 is converged to < 0.5%. The rank grows with ``n_delta``, so the Woodbury setup costs ``n_delta``:sup:`3` and the memory ``n_delta``:sup:`2` - for large multi-tracer runs pass a smaller value through ``ng_kwargs``.

**PB.** The power spectrum-bispectrum cross-covariance contracts one field of :math:`\hat P` with a side of the triangle and closes a bispectrum with the other, so the other tracer of :math:`\hat P` takes the place of the shared side,

.. math::

   C[\hat P^{ab}_{\ell_i}, \hat B^{def}_{\ell_j}] = (2\ell_i+1)(2\ell_j+1)\frac{\delta^K_{k q_1}}{N_k}\int\frac{\mathrm{d}\Omega}{4\pi}\,
   \mathcal{L}_{\ell_i}(\mu_1)\mathcal{L}_{\ell_j}(\mu_1)\Big(\hat P^{ad}\hat B^{bef*} + (-1)^{\ell_i}\hat P^{bd}\hat B^{aef*}\Big) + 2\ \text{perms}.

The mode count here is exact - the triangles on each mode of a shell sum to :math:`N^T` - with :math:`N_k` the shell's exact mode count. :math:`BB` and :math:`PT` can use the thin-shell one, as there its :math:`S_2` cancels against the mode average, but :math:`PB`'s does not: with the thin-shell :math:`N_k`, :math:`PB` would be :math:`S_2` too large, 8% on the first shell, and the multi-tracer joint covariance indefinite. With ``n_avg`` the shared mode's :math:`|q|` runs over the nodes across the shell, and :math:`\hat P` is taken there with :math:`\hat B` - on the bin centre it would be up to ~20% off on the first :math:`k`-bin. For consistency with :math:`BB + PT` the tracer exchange of the clustering part is again the squeezed one - with the exact exchange the multi-tracer joint covariance is not positive definite. For the real-space monopole this is :math:`2\hat P\hat B/N_k` per shared side.

With these choices the Gaussian :math:`C_{PP}`, :math:`BB + PT` and :math:`PB` follow from one model, in which each triangle responds to the power in its shared modes. In multi-tracer forecasts :math:`PB` can *improve* constraints (e.g. on :math:`f_{\rm NL}`) through sample-variance cancellation.

Implementation
~~~~~~~~~~~~~~

After the azimuthal integrals, the non-Gaussian terms depend on the configurations only through :math:`\mu` of the shared mode, so with ``n_mu`` Gauss-Legendre nodes they are a low-rank product, :math:`C^{\rm NG} = W\Xi W^\dagger`: one column of :math:`W` per :math:`k`-shell, :math:`\mu`-node and tracer, and :math:`\Xi` coupling columns only within a shell. The rank does not depend on the number of triangles, and the inverse follows from the Woodbury identity

.. math::

   \left(D+W\Xi W^\dagger\right)^{-1} = D^{-1} - D^{-1}W\Xi\left(I+W^\dagger D^{-1}W\Xi\right)^{-1}W^\dagger D^{-1},

with :math:`D` the Gaussian covariance (block diagonal in :math:`k`-bins and triangles), so the dense covariance is never formed.

.. class:: forecast.covariances.BBCovBk(fc, cov_terms, ln, sigma=None, n_mu=12, n_psi=8, pt=True, n_delta=3, n_avg=None)

   :math:`BB` (+ :math:`PT` with ``pt=True``) bispectrum covariance for a ``BkForecast``, as the factors ``U``, ``lam``. ``n_psi`` sets the quadrature over each triangle's rotation about the shared side, ``n_delta`` the nodes across the shared shell for the mode counting and ``n_avg`` those over the other two sides for the bin average (see above; ``None`` is 4, or 0 - the bin centre - with ``bin_avg=False``). ``pt=False`` (:math:`BB` alone, with the exact tracer exchange) is a diagnostic only.

.. class:: forecast.covariances.PBCov(pk_fc, bb, ln)

   Power spectrum-bispectrum cross-covariance, pairing ``pk_fc`` (a ``PkForecast`` with the same tracers and :math:`k`-bins) with the columns of ``bb``. Neglects the connected (tetraspectrum) term.

.. class:: forecast.covariances.WoodburyInvCov(blocks, lam, n_shell, chunk=1024)

   The Woodbury inverse for one data vector (bk) or several (pk and bk). ``contract(d1, d2)`` gives :math:`d_1^\dagger C^{-1} d_2`. Only holds arrays, so it pickles with the ``Sampler``.

.. class:: forecast.covariances.PTTreeCovBk(fc, cov_terms, ln, n_mu=12, n_psi=16, channels="stu3", shot=True, chunk=64)

   The :math:`PT` term with the full tree-level trispectrum (``numeric_mu.bk.get_T_tree`` - exchange channels ``s``, ``t``, ``u`` and ``3`` for :math:`T_{3111}`, Newtonian kernels). Dense, :math:`(N_{\rm tri} n_{\rm rows})^2`, so only for small :math:`k_{\rm max}` - a check on the collapsed limit used by ``BBCovBk``, not wired into ``FullForecast``.

Internally ``BkForecast.get_inv_cov`` returns a ``WoodburyInvCov`` when ``cov_ng`` is set, and ``core.joint_inv_cov`` builds the joint one; ``core.contract`` handles both the block-diagonal Gaussian inverse and these.

Comparison with Simulations
---------------------------

Bispectrum monopole covariance compared to that measured from the dark matter particles of 100 fiducial `Quijote <https://quijote-simulations.readthedocs.io/en/latest/index.html>`_ simulations at :math:`z=0`, in real and redshift space. The bins are :math:`3 k_f` wide (``s_k=3``).

There is no rescaling to the simulations - the Gaussian covariance is normalised by :math:`(2\pi)^3/V_{123}`. For :math:`k_1 < 0.1\,h/{\rm Mpc}` the measured variance is on average 23% (real space) and 28% (redshift space) above the Gaussian one, and with the non-Gaussian terms above (``cov_ng``) the two agree to within 10%. They agree to 15% for :math:`0.1 < k_1 < 0.14\,h/{\rm Mpc}`, and on smaller scales the tree-level covariance falls increasingly below the simulations. In redshift space the theory has FoG damping with ``sigma=4.7`` :math:`{\rm Mpc}/h`, fitted to the measured :math:`P_2/P_0` and not to the covariance.

.. image:: images/Covariance_comp.png
   :alt: Comparison of theory to measured covariance
   :width: 700px
   :align: center

Top: the diagonal of the covariance, :math:`C^B_{00}`, for all triangles ordered by :math:`k_1`. Bottom: simulations over theory, for each triangle (small points) and averaged over each :math:`k_1` block (large points). Dark dashed lines are where :math:`k_1` steps, and faint ones where :math:`k_2` steps, just after the isosceles :math:`k_2 = k_3` triangles.

The bispectrum quadrupole agrees similarly. The Gaussian power spectrum covariance agrees up to :math:`k \approx 0.1\,h/{\rm Mpc}` - beyond that there is no non-Gaussian term for the power spectrum, so it misses the extra variance and the correlations between :math:`k`-bins.

The power spectrum-bispectrum cross-covariance (``PBCov``, included with ``cov_ng`` in a joint analysis) is compared in the same way below, for the monopoles in redshift space:

.. image:: images/Covariance_PxB.png
   :alt: Power spectrum-bispectrum correlation from simulations and theory
   :width: 700px
   :align: center

Left and middle: the correlation coefficient of each :math:`k`-bin with each triangle, both normalised by the theory variances. It is only nonzero in the theory where the :math:`k`-bin is a side of the triangle, and is largest for squeezed triangles. Right: those pairs against each other. Summed over them, the simulations are :math:`0.91 \pm 0.09` of the theory for :math:`k_1 < 0.1\,h/{\rm Mpc}` and :math:`1.17 \pm 0.08` for :math:`0.1 < k_1 < 0.16\,h/{\rm Mpc}`. With 100 simulations each pixel has a scatter of up to :math:`\sim 0.1`.

Analytical Expressions
----------------------

Analytically-mu multipole covariance expressions (exported from Mathematica) are also available for the Newtonian tree-level case, optionally including FoG damping.

- **Power spectrum**: ``pk.COV`` provides methods ``N00()``, ``N20()``, ``N22()``, ``N40()``, ``N42()``, ``N44()`` (even) and ``N11()``, ``N31()``, ``N33()`` (odd) for :math:`C[P_{\ell_1}, P_{\ell_2}](k)`.
- **Power spectrum numerical**: ``pk.COV_MU`` provides ``cov_l1l2(term1, term2, l1, l2, ...)`` for numerically integrating arbitrary term pairs.
- **Bispectrum**: ``bk.COV`` provides analytical multipole methods (e.g. ``N00()``, ``N20()``, ``N00_00()``) with naming convention ``Nab_cd`` for :math:`C[B_{\ell_1=a,m_1=b}, B_{\ell_2=c,m_2=d}]`. When ``sigma`` is set, ``bk.COV`` automatically switches to numerical :math:`\mu`-:math:`\phi` integration via its ``ylm()`` method.

Wide-separation corrections to the covariance
---------------------------------------------
