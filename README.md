## Multiple Sclerosis Lesion Segmentation

Team name: **FEA-MS**

Project members and roles:
- **Emir Baručija**: reduction of false positive candidates
- **Farah Piralić**: segmentation of raw scans and candidate generation
- **Asja Smječanin**: data preprocessing, results evaluation

In this project, we aim to develop model capable of automatically segmenting multiple sclerosis lesions. Magnetic Resonance Imaging (MRI) scans are used as data. First we preprocess them,  removing any non-brain tissues, such as the skull and scalp, to focus our model only on brain tissue. Since training of full-scans is computationally infeasible, we crop patches around lesions. Segmentation is a two-stage process, which consists of candidates detection with nnU-Net, and false positie reduction with classification model. Main metrics include Dice score, absolute volume difference, lesion-wise precision and f1 score.

**Baseline:** FLAIR intensity threshold after z-scoring within the brain mask, with removal of components smaller than 3 voxels.

**Split:** 5-fold cross-validation on the 53 training patients, grouped by patient so that all scans of one patient are in the same fold. The 22 test patients are evaluated once, at the end.

**Metric:** lesion-wise F1. A lesion is a 3D connected component (26-connectivity) of at least 3 mm³, in both the prediction and the reference. A predicted lesion counts as detected if it matches a reference lesion with IoU ≥ 0.35 (one-to-one, highest IoU first). The looser ISBI-2015 rule (overlap by at least one voxel) is reported as a sensitivity check. Dice, absolute volume difference, and lesion-wise recall and precision are reported as supporting numbers.

**Open risk:** the second stage can only remove candidates, so a lesion missed by nnU-Net cannot be recovered. We will measure the lesion-wise recall of nnU-Net at several thresholds and pick the candidate threshold on the cross-validation folds.
