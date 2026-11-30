# Approach

- **Baseline:** threshold the FLAIR intensities, normalised (z-scored) within the brain mask, and remove lesions smaller than 3 voxels. The threshold is tuned by cross-validation on the training patients.
- **Reference:** nnU-Net (3D, full resolution), trained on FLAIR, T1-w and T2-w with the same patient-grouped cross-validation, and applied to the whole brain volume.
- **Proposed:** the same nnU-Net, run at a lower threshold so that it misses fewer lesions, produces candidate lesions; a 3D classifier then examines a crop around each candidate in all three sequences and removes the false positives.
