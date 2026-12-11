# Symmetry axes of Galactic planetary nebulae measured with deep learning

Code, catalogue and trained networks for the paper *Symmetry axes of Galactic planetary nebulae measured with deep learning in the HASH database* (N. Aksaker, Monthly Notices of the Royal Astronomical Society, MN-26-3658-P, revised version R1), a shortened methods and catalogue version of the earlier manuscript *Deep learning of the symmetry axes and morphologies of planetary nebulae in the HASH database*. The catalogue and all earlier numbers are unchanged (selection down to a HASH major diameter of 2 arcsec, 292 bipolars outside the bulge region, injection limits on a grid of 0.01 with 10,000 samples per step, three dimensional injections in `scripts/41_inject3d_rev8.py`). This version adds the tests on ambiguous and axisless nebulae (`scripts/53_ambiguous_axes.py`) and the cross match with the Gemini H-alpha classes of Pignata, Weidmann & Mast (2026, MNRAS 553, stag1980; `scripts/54_pignata_crossmatch.py`).

A ResNet18 axis network is trained on visual position angles to measure the symmetry axes of HASH True planetary nebulae (PNe) in IPHAS, VPHAS+ and SHS H-alpha images, using the exact transformation of an axis under rotation and reflection as augmentation and eight-rotation test-time averaging. A YOLO26 nano segmentation network and a ResNet18 classification network provide masks and morphological classes. The axes are used to test the alignment of bipolar and elliptical PNe with the Galactic plane.

## Contents

| Path | Content |
|---|---|
| `data/catalogue_pa.csv` | Position angle catalogue for 2368 PNe (columns described below) |
| `data/pa_cnn_cv.csv` | Out-of-fold axis predictions, folds and visual labels for the 350 labelled PNe |
| `data/pa_final.csv` | Adopted axes (out-of-fold for labelled PNe) with sample flags used in the alignment tests |
| `data/morph_cv.csv` | Out-of-fold class probabilities of the classification network |
| `data/tan_comparison.csv` | Network and visual axes of the Tan et al. (2023) binary and high-adf PNe |
| `data/supp_binaries.csv` | PNe with known close binary nuclei matched to HASH (compilation of D. Jones, accessed 2026-10-13) |
| `data/ambiguous_axes.json`, `data/ambiguous_axes.csv` | Network and moment errors by the spread of the four moment axes, discordant visual axes and the consistency of round and stellar PNe |
| `data/pignata_crossmatch.txt` | Cross match of the classes of Pignata et al. (2026) with HASH, the classification network and the catalogue |
| `data/*.json` | All numbers quoted in the paper; the authoritative outputs are those written by `scripts/run_cut.sh` (CUT=2). Only the image cutouts (about 1.2 GB) are not included. They are reproduced by `scripts/01_fetch.py` from the CDS hips2fits service and are also available on request |
| `data/hash_master.csv` | Input sample: HASH True PNe with diameters, classes and the Galactic components and distances of Erzincan et al. (2025) |
| `data/hash_coverage.csv`, `data/mocs/` | Survey coverage (CDS MOCs) |
| `refs/pa_tables/` | Visual position angles from Weidmann & Diaz (2008), Rees & Zijlstra (2013), Corradi et al. (1998) and Tan et al. (2023), with a README on frames and axis definitions |
| `scripts/` | Pipeline (see `run_all.sh` for the order) |

Trained weights are attached to the GitHub releases (v1.0 holds the axis and segmentation networks, v1.1 the classification network): `pa_cnn_full.pt` (axis network trained on all 350 labels), `morph_full.pt` (classification network trained on all 2332 R, E, B and S PNe with the settings of `scripts/09_morph_classifier.py`, written by `scripts/61_morph_full_save.py`) and `yolo26n-seg_s{0,1,2}.pt` (segmentation networks, three seeds).

## Revision 1 (MN-26-3658-P.R1)

Scripts added for the reviewer's comments: `55_projection_alignment.py`, `55b_local_coherence_checks.py` and `55c_tab_projection.py` (alignment tests that account for the position of the Sun: sky regions of Weidmann & Diaz 2008, three dimensional orientation models with the distances of Erzincan et al. 2025, pair coherence and three dimensional injections), `56_region1_excess.py` (region I of Weidmann & Diaz), `57_label_sources.py` (label sources and sizes), `52b_reflection_table.py` (reflection scan by class), `59_seed_summary.py` (summary accuracies over five seeds), `60_survey_accuracy.py` (cross validation error by survey), `61_morph_full_save.py` (classification network weights), `62_shs_direction_errors.py` (uncertainties of the SHS directions) and `58_fig_alignment_rev1.py`, `63_fig_schematic_rev1.py` (revised figures). Their outputs are the corresponding files in `data/`.

## Catalogue columns (`data/catalogue_pa.csv`)

HASH identifier, PN G designation, name, coordinates, HASH class and diameters (arcsec), survey of the cutout, axes and axial ratio of the classical mask, `mask_trusted` (mask passed the quality criteria), `PA_moment` (mask moment, deg east of north), `PA_cnn` (axis network, deg east of north), `GPA_cnn` (Galactic position angle, deg from Galactic north through east), `R_TTA` (consistency over eight rotations), `HASH_PA` (visual position angle in HASH, where available), and the flags `flag_reliable` (B, E, I or A class, HASH major diameter >= 2 arcsec, R_TTA >= 0.8), `flag_below_labels` (HASH major diameter below 4 arcsec, smaller than any training label),  `flag_round` (R or S class), `flag_SHS` (SHS image, axes carry an instrumental orientation preference) and `flag_out_of_fold` (labelled PN, out-of-fold axis given).

`flag_reliable` marks the catalogue axes of usable quality. The alignment samples of the paper are subsets of it, namely the bipolar (and elliptical, mask axial ratio below 0.85) PNe with `flag_SHS == 0`, split into the bulge region (|l| < 10 deg, |b| < 10 deg) and the rest; the reweighted error model of `scripts/40_revision8_limits.py` uses the unlabelled bipolars of this flag outside SHS images, so it shares the 2 arcsec cut of the alignment sample.

## Reproducing

```
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
mkdir -p weights   # place yolo26n-seg.pt (Ultralytics, COCO pretrained) here
PY=python ./run_all.sh
```

`run_all.sh` runs the full pipeline, including the later revision analyses (scripts 25 to 50) and finally `scripts/run_cut.sh`, which regenerates every number that depends on the size cut with `CUT=2`. Scripts that write tables or figures (`14_tables.py`, `fig_*.py`, `44_tab_3d.py`, `49_cut_stats.py`) write into a `paper_mlst/` folder (and `fig_ac.py` into `paper_ac/figures/`), which is not part of this repository. `train_networks.sh` lists every further axis network run (seeds, fold assignments, ablations, von Mises head, D8 network, label checks and learning curve) with its environment switches. The ten labels of exactly 0 deg (probable placeholders) are kept in training; the network trained without them is `PA_EXCL=zero PA_TAG=_nozero` and is summarised by `28_revision4_training.py`.

Image cutouts are downloaded from the CDS hips2fits service (about 1.1 GB) and are not included. Training used an Apple M1 GPU (MPS), which is not bit-for-bit deterministic, so medians can differ by a few tenths of a degree between runs.

## Data sources

HASH PN database (Parker et al. 2016; hashpn.space); IPHAS DR2, VPHAS+ DR4, SHS, DECaPS DR2 and Pan-STARRS DR1 through CDS hips2fits; visual position angles from the papers listed above; close binary central stars from the compilation of D. Jones (http://www.drdjones.net/bcspn/; Jones & Boffin 2017).

## Licence

Code under the MIT licence. The catalogue may be used with citation of the paper. Literature tables remain the work of their original authors and should be cited accordingly.
