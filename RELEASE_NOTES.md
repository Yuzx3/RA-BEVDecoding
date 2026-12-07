# Dual-Dataset Release

## Source

- Base: Yuzx3/RA-BEVDecoding, commit b2599c4106057e16e6b639c0be78d7cc78a0d8a2.
- Local source blobs were checked against the published Git tree before packaging.
- Original projects and the remote repository were not modified.
- Old nested configuration files and the duplicate integration installer/overlay are excluded.
- configs/ contains only dair.yaml and rcooper.yaml. No default.yaml inheritance is required.

## Configuration provenance

- DAIR architecture and loss settings derive from the existing local dair_oar_k48.yaml. Private absolute paths were replaced with editable top-level paths.
- The release uses a new 60-epoch recipe consistent with the manuscript's stated schedule; the local K=48 file used 100 epochs. This is NOT a claim that old checkpoints were trained with the new recipe.
- ImageNet backbone initialization is retained. This is not all-random initialization.
- DAIR training batch size is 4; RCooper is 2. Neither is asserted to reproduce the original paper batch size.
- RCooper spatial settings follow the supplied manuscript: 0.5 m pillars, 200 x 200 fused BEV, 10 x 10 regions, K=75, 512 x 512 input. The remaining inherited settings require real-data validation.
- Source-image size 1080 x 1920 and static camera_height=6.0 are editable defaults, not measured RCooper calibration values. Confirm them for the converted data.
- The existing LSSV2XTransform height-plane/ray construction is preserved; dbound=[-2,0,90] means two plane offsets and a bin count in this implementation.
- The loader's existing deterministic resize/crop and BEV augmentation behavior is preserved. No unsupported augment3d fields are added to suggest augmentation that the loader does not consume.
- DAIR NMS arrays are expanded to match the two actual task groups, preserving the legacy effective values (first task circle, second task rotate).

## Runtime changes

- Training and evaluation load each YAML non-recursively.
- Dataset preflight also checks the first frame's actual source-image dimensions against the configured width/height.
- Training defaults for validation interval, retained checkpoints, and ranking metric are read from the selected YAML.
- Restored the existing local Top-K checkpoint hook and registered it after validation. The public entry previously set its configuration without registering the hook. Only ranked checkpoints in the run directory are eligible for removal; latest.pth points to the best retained checkpoint.
- BEV fusion aligns encoder features and observation maps to the configured adaptive decoder lattice. This prevents a 400 x 400 LiDAR grid from forcing RCooper's 200 x 200 decoder to receive the wrong shape. Bilinear resampling uses the existing alignment operation.
- Model supervision and evaluation formulas otherwise remain unchanged, including center-tile observation sampling in regional targets and rotated BEV IoU in RCooper evaluation.
- Fixed two invalid empty-string literals in the bundled pypcd Sphinx documentation configuration; this does not affect detection.

## Scope

This package supports the full model on the two datasets. It does not include random-selection or input-channel ablation variants, and it does not certify historical AP/FLOPs/latency values.

Configuration/synthetic checks are recorded in VALIDATION.json when run by the packager. Full-model CUDA inference, training, and real-data evaluation must be performed in the original compatible Linux environment.
