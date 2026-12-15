# Vendored third-party data: AAL3 atlas

Source: fetched via `nilearn.datasets.fetch_atlas_aal()`, which mirrors
https://www.gin.cnrs.fr/ (GIN, CNRS) — primary URL failed at fetch time in this
project's spike; nilearn's built-in fallback (https://osf.io/6jngh/download)
succeeded automatically.

Reference: Rolls, E.T., Huang, C.-C., Lin, C.-P., Feng, J., Joliot, M. (2020).
"Automated anatomical labelling atlas 3." NeuroImage, 206, 116189.
(AAL3 supersedes the original AAL atlas: Tzourio-Mazoyer et al., 2002.)

No standalone LICENSE file was bundled with the downloaded archive. AAL is a
long-standing, widely-used academic neuroimaging resource, customarily used
freely for research with citation of the above paper — this NOTICE records
provenance honestly rather than asserting license terms this project cannot
quote verbatim.

Vendored (``AAL3v1.nii``) rather than fetched at container
runtime, to avoid a network dependency at startup and keep this service's
build reproducible.

# Vendored third-party data: MNI152 T1 template (`mni152_t1_2mm.nii.gz`)

Source: `nilearn.datasets.load_mni152_template(resolution=2)` — nilearn's
bundled/fetched copy of the standard FSL-distributed MNI152 nonlinear T1
template (ICBM152, 2mm isotropic).

**Confirmed on review: this template's grid does NOT match `AAL3v1.nii`'s own
grid** (different shape — `(99, 117, 95)` vs `(91, 109, 91)` — and a different
affine/origin, not just a different resolution). Registering PET into this
template's space is therefore only the intermediate step; `suvr.py` resamples
`AAL3v1.nii` onto the exact grid of whatever PET-in-"MNI" volume it is given
(SimpleITK nearest-neighbor, label-preserving) before computing ROI masks, so
correctness never depends on the two vendored files coincidentally sharing a
grid.

Vendored (not fetched at container runtime) for the same reproducibility
reason as the AAL3 atlas above.
