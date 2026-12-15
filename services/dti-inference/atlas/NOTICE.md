# Vendored third-party data: MNI152 T1 template (`mni152_t1_2mm.nii.gz`)

Identical file, identical provenance, as `services/pet-inference/atlas/NOTICE.md`'s
MNI152 entry (`nilearn.datasets.load_mni152_template(resolution=2)`) — duplicated
here rather than shared across containers, matching this project's choice of 3
fully independent Docker images (see the exec plan / design doc for the
per-modality rationale).

**No JHU ICBM-DTI-81 white-matter atlas is vendored here.** A real attempt was
made to source it (checked `nilearn.datasets`, `templateflow`, and `dipy.data`'s
fetchers directly — none ship or fetch this atlas, unlike AAL3 for PET, which
`nilearn.datasets.fetch_atlas_aal()` handles cleanly). Rather than pull an
unverified third-party mirror with unclear licensing, the cingulum ROI is
instead defined as an anatomically-positioned MNI-space search window (white
matter dorsal to the splenium of the corpus callosum, following the classic
two-ROI cingulum placement described in Wakana et al. 2004, "Fiber tract-based
atlas of human white matter anatomy," Radiology) combined with a per-subject
FA>0.3 threshold within that window -- see `roi_extraction.py`. This is a
genuinely computed, adaptive ROI (not a fixed fabricated value), but it is a
coordinate-window heuristic, not full atlas-guided tract segmentation -- a
real, deliberately-scoped precision tradeoff, on top of (not a replacement
for) the existing affine-only-registration caveat shared with PET.
