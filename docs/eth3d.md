# Second dataset: ETH3D SLAM

This experiment tests whether the results on TUM RGB-D carry over to other scenes and another camera. The models, the failure label, the score variants and the combination are those of the TUM run. Nothing is selected or tuned on ETH3D.

Order of work: the complete TUM experiment was first repeated from scratch and compared with the committed results ([section 1](#1-tum-repeated-first)). ETH3D was run only after that, with the same code.

## 1. TUM repeated first

```bash
bash scripts/reproduce_tum.sh manifests     # the five group lists, from the raw data
bash scripts/reproduce_tum.sh model vggt    # inference, errors, scores, cameras, reverse pass
bash scripts/reproduce_tum.sh model pi3
bash scripts/reproduce_tum.sh evaluate      # detection tables and the comparison
```

The output goes to a separate folder. `scripts/check_reproduction.py` compares it with `results/` value by value.

**Group lists.** `wp2_overlap` and `wp2_isolated` are byte-identical, and so is `wp2_blur` when it is made from the committed clean list. In a run from the raw data, `wp1_clean` and the two lists made from it (860 entries) have the same groups, images, blur directions and added images, but other values in the four descriptive fields `info.overlap_*`. Reason: the committed clean list was made in session 1 with undistorted images, before raw images became the default. With `undistort=True` the committed values come out exactly for all 192 clean groups, from which the other two lists take them. One of the four fields, `overlap_best_min`, did not exist yet in session 1. No score, label or result uses these fields.

**Results.** Done on 29 December 2026 on another rented RTX 4090 (PyTorch 2.14.1), for both models, all five scenarios (1,124 groups) and both passes. Of 88 compared files, 80 are exactly equal (full list: `results/eth3d/tum_reproduction.txt`). These include all pose and depth errors, all scores, the predicted cameras and all detection tables, so every number in the report's tables that comes from them is reproduced. The other 8:

| Files | Difference |
|---|---|
| `wp1_clean`, `wp2_blur`, `wp2_distractor` (group lists) | only the descriptive fields explained above |
| `stability/vggt_*/stability_groups.csv` (5 files) | at most 4·10⁻¹⁴, rounding of the CPU. The predicted poses behind them are exactly equal |

Left out of the comparison: columns with run times, and 104 groups of the camera files. Those are unchanged copies of clean groups that the committed files do not contain. Not repeated: group size, natural blur and image removal, which are not part of the ETH3D run.

## 2. Data

Schöps, Sattler, Pollefeys: *BAD SLAM: Bundle Adjusted Direct RGB-D SLAM*, CVPR 2019. [Datasets](https://www.eth3d.net/slam_datasets), [format](https://www.eth3d.net/slam_documentation). ETH3D SLAM is not in the training data listed in the papers of VGGT and π³. π³ was also trained on an internal dataset that is not described.

```bash
scripts/download_eth3d.sh sfm_garden sfm_bench sfm_house_loop sfm_lab_room_1 desk_3 table_3 sofa_1 plant_scene_1
```

| Sequence | Scene | Images | used (with pose) | Pixels with depth | Clean groups | Mean overlap | Groups with a step > 0.7 s | Base groups |
|---|---|---|---|---|---|---|---|---|
| sfm_garden | garden, outdoors | 674 | 674 | 70% | 32 | 0.56 | 0 | 10 |
| sfm_bench | bench, outdoors | 660 | 640 | 45% | 31 | 0.73 | 2 (max 1.8 s) | 10 |
| sfm_house_loop | around a house, outdoors | 556 | 556 | 18% | 27 | 0.56 | 0 | 10 |
| sfm_lab_room_1 | electronics lab | 263 | 263 | 43% | 12 | 0.56 | 0 | 6 |
| desk_3 | several tables, hall | 2,061 | 1,926 | 50% | 47 | 0.52 | 9 (max 1.5 s) | 10 |
| table_3 | table, hall | 1,180 | 834 | 55% | 20 | 0.84 | 7 (max 5.4 s) | 10 |
| sofa_1 | sofa, hall | 976 | 764 | 72% | 18 | 0.76 | 6 (max 3.4 s) | 9 |
| plant_scene_1 | sofa, table and plant, hall | 740 | 669 | 56% | 15 | 0.76 | 3 (max 2.0 s) | 7 |

Images without a valid pose are dropped, so the time between two images of a group can be longer than planned. TUM has the same effect (7 of 192 clean groups, up to 16 s in fr2_desk) and those groups were kept there, so they are kept here as well. The mean overlap of the TUM clean groups is 0.70.

The sequences were chosen before any model was run on them, from the frame counts, the pose coverage and sample images. Two more were looked at and left out: `large_loop_1`, because half of its images have no valid pose, and `camera_shake_2`, because it shows a single table.

## 3. What was done to the data

Every difference to the TUM run is listed here. The original files are never changed; all steps happen when an image is loaded.

| Step | TUM | ETH3D | Reason |
|---|---|---|---|
| Intrinsics | one fixed set per camera | `calibration.txt` of each sequence | each sequence has its own calibration |
| Image size | 640×480 | cropped around the centre to 739×458 | the `sfm_*` images are 743×465, the others 739×458; a group and its added image must have the same size. Image, depth and principal point are cut in the same way (checked against the original files, 12 images per sequence). 4 columns and 7 rows are lost, the principal point is moved, nothing is resampled |
| Poses, hall | motion capture, interpolated to the image time, gaps up to 50 ms | the same | |
| Poses, `sfm_*` | – | the pose of the image itself (time stamps within 1 ms); images without one are dropped | Structure-from-Motion gives one pose per image. Interpolating would invent poses for images that could not be registered |
| Time between images | 10 frames = 0.33 s | hall: 10 frames = 0.37 s; `sfm_*`: 5 frames = 0.37 s | 27.1 and 13.6 images per second instead of 30 |
| Start of the next group | 40 frames later | hall: 40, `sfm_*`: 20 frames later | groups share half of their images, as on TUM |
| Blur length | 5, 15, 30, 50 px | 5.8, 17.3, 34.6, 57.7 px | factor 739/640: the smear covers the same share of the image width |
| Unrelated image | from three fr3 sequences that are not evaluated | hall groups: from `sfm_garden`, `sfm_bench`, `sfm_house_loop`; `sfm_*` groups: from the four hall sequences | it has to show another place, taken with the same camera |

Unchanged: eight images per group, the kernel of the blur, its random directions, blur on one image (never the first) or on all, an added image in first or middle position, up to ten base groups per sequence without shared images, and the seed (0). The image from the same scene is chosen by the same rule: at least 3 s from every image of the group and less than 5% overlap with each of them, in both directions.

Images are used as recorded. They are darker than those of TUM and have no white balance; neither was corrected.

## 4. Check of the group lists

| Scenario | Groups | Made of |
|---|---|---|
| clean | 202 | |
| blur | 648 | 72 base groups × (unchanged copy + 4 lengths × one or all images) |
| added image | 288 | 72 unchanged copies, 144 with an unrelated image, 72 with an image from the same scene |

Without the unchanged copies, that is 994 groups. All group names are unique.

**Same-scene images were checked before any model was run.** The 5% rule compares only pixels with a measured depth. On ETH3D this misses overlap: in `sfm_bench_clean_s5_00480` the same planks of the bench are visible in the group and in the added image, but the rule reports 0%, because the bright planks have no depth. Therefore `scripts/check_added_images.py`

1. fills every hole with the nearest measured depth and computes the overlap again. Groups with 10% or more are dropped: `desk_3_clean_s10_01400` (16%), `desk_3_clean_s10_01480` (11%) and `sfm_bench_clean_s5_00000` (10%). On TUM the same calculation gives at most 7%, so nothing had to be dropped there.
2. drops the same-scene image for all of `sfm_bench` (five base groups, one of them already in the list above). All its images show the same bench, and filling cannot recover the planks.

This removes 14 of 302 groups. All 43 added images were also looked at next to their group; no other visible overlap was found, apart from small shared parts that the rule allows. The numbers for each image are in `manifests/added_image_check.csv`. For 24 of the 36 base groups in the hall, no same-scene image exists at all, because the camera always looks at the same object. The added image is never part of the pose error or the failure label.

## 5. Known weak points

- The poses of the `sfm_*` sequences come from Structure-from-Motion, which is based on feature matches. The epipolar check, the two-view reference and the image-only baseline use feature matches as well and could look better than they are. The results are therefore listed separately for `sfm_*` and the hall.
- Depth is measured by active stereo and has holes, most of all in `sfm_house_loop` (18% of the pixels have a value; TUM: 77%). The failure label uses only poses. The label *hidden* and the overlap use depth and are less reliable there.

## 6. Run and results

```bash
export DATA=data/eth3d_slam
bash scripts/run_eth3d.sh manifests
bash scripts/run_eth3d.sh model vggt
bash scripts/run_eth3d.sh model pi3
bash scripts/run_eth3d.sh evaluate
```

The last step also evaluates the held-out TUM sequences with the same three scenarios (`tum_same_scenarios_*`). The pooled numbers of the report cannot be compared directly, because they also contain the wide-baseline and isolated groups.

Run on 29 December 2026 on an RTX 4090 (PyTorch 2.14.1). The first pass of the reverse-pass script gives exactly the main run for all 1,138 groups of both models.

### Failures

Failed groups (AUC@30 < 0.7), without the unchanged copies:

| | VGGT, ETH3D | VGGT, TUM | π³, ETH3D | π³, TUM |
|---|---|---|---|---|
| clean | 28 / 202 (14%) | 5 / 161 (3%) | 15 / 202 (7%) | 5 / 161 (3%) |
| all three scenarios | 277 / 994 (28%) | 113 / 571 (20%) | 109 / 994 (11%) | 56 / 571 (10%) |
| unrelated image first | 65 / 72 | 34 / 37 | 1 / 72 | 1 / 37 |
| unrelated image in the middle | 5 / 72 | 2 / 37 | 1 / 72 | 1 / 37 |
| same-scene image first | 29 / 36 | 11 / 20 | 6 / 36 | 2 / 20 |
| same-scene image in the middle | 7 / 36 | 2 / 20 | 6 / 36 | 2 / 20 |
| all images blurred, longest smear | 62 / 72 | 33 / 37 | 38 / 72 | 20 / 37 |

TUM: held-out sequences.

- **The order effect of VGGT is confirmed.** An unrelated first image breaks 65 of 72 groups. In the reversed order, where the same image comes last, 6 of 72 fail. π³ is not affected.
- **New: failures without any perturbation.** 24 of the 28 clean failures of VGGT and 14 of the 15 of π³ are in `sfm_garden` (lawn, ivy, rocks); the others are in `sfm_bench`. No clean group fails in the other six sequences.
- **The true poses of these groups are right.** `scripts/check_true_poses.py` compares the matches with the true and with the predicted cameras. In the failed garden groups, 95% of the matches (median) are within 1 px of the true epipolar geometry and 65% of the predicted one (VGGT; π³: 94% and 51%). Both models underestimate the focal length there (VGGT 326 px instead of 509 px, π³ 404 px instead of 633 px, each at the image size of the model), and the direction of motion is off by 14 to 15° in the median.

### Detection

AUROC over all three scenarios, with 95% intervals. All score variants come from TUM. The TUM columns are the held-out sequences with the same three scenarios.

| Score | VGGT, ETH3D | VGGT, TUM | π³, ETH3D | π³, TUM |
|---|---|---|---|---|
| reverse pass | 0.91 [0.88, 0.95] | 0.98 [0.96, 0.99] | 0.89 [0.86, 0.92] | 0.89 [0.84, 0.93] |
| focal length spread | 0.81 [0.76, 0.86] | 0.92 [0.89, 0.94] | 0.77 [0.71, 0.83] | 0.80 [0.71, 0.88] |
| combination of five | 0.80 [0.75, 0.85] | 0.94 [0.91, 0.96] | 0.74 [0.68, 0.83] | 0.85 [0.79, 0.90] |
| depth vs. points | 0.79 [0.75, 0.83] | 0.90 [0.87, 0.93] | – | – |
| confidence | 0.79 [0.74, 0.83] | 0.88 [0.83, 0.93] | 0.81 [0.75, 0.88] | 0.60 [0.46, 0.79] |
| epipolar check | 0.72 [0.65, 0.78] | 0.92 [0.88, 0.95] | 0.64 [0.56, 0.75] | 0.85 [0.78, 0.91] |
| multi-view | 0.71 [0.67, 0.75] | 0.81 [0.76, 0.87] | 0.67 [0.60, 0.73] | 0.78 [0.61, 0.87] |
| images only | 0.67 [0.62, 0.72] | 0.84 [0.81, 0.88] | 0.77 [0.68, 0.85] | 0.91 [0.87, 0.94] |
| two-view reference | 0.62 [0.55, 0.70] | 0.87 [0.83, 0.91] | 0.59 [0.51, 0.72] | 0.88 [0.82, 0.93] |

- **The reverse pass carries over best on the groups that were tested** (see the next section for a case that was not). It has the highest AUROC for both models, and its lead over every other score excludes zero (VGGT: at least +0.10 [+0.07, +0.15], against the focal length spread; π³: at least +0.08 [+0.02, +0.15], against the confidence). Leaving out any one sequence gives 0.90 to 0.97 (VGGT) and 0.89 to 0.91 (π³). Failure limits between 0.5 and 0.85 give 0.90 to 0.94 (VGGT) and 0.80 to 0.92 (π³).
- **The scores based on image matches carry over much worse.** The epipolar check falls from 0.92 to 0.72 for VGGT and from 0.85 to 0.64 for π³. The two-view reference and the images-only baseline also fall clearly.
- **If the least reliable 20% of the groups are rejected** by the reverse pass, the failure rate falls from 28% to 13% (VGGT) and from 11% to 4% (π³).
- **Limit of the reverse pass: errors that do not depend on the order.** All 24 failed clean garden groups of VGGT and all 14 of π³ also fail in the reversed order. For VGGT, the two runs differ by only 2.2° in the median there, although the direction of motion is wrong by 14.5°. Within `sfm_garden` the AUROC of the reverse pass is only 0.68 (VGGT) and 0.83 (π³); without this sequence it is 0.97 and 0.90.

### Is the test fair to the reverse pass?

Not entirely, for VGGT. The added image is in first or in middle position, never last. In last position the prediction is fine, but the reversed run breaks, and the disagreement is as large as with the image first. The score shows that the two runs differ, not which of them is wrong. `scripts/check_reverse_pass.py` adds this case from the stored runs: the reversed run of a group with the image first is the run of a group with the image last. The full output is in `results/eth3d/reverse_pass_check.txt`.

| AUROC of the reverse pass | VGGT, TUM | VGGT, ETH3D | π³, TUM | π³, ETH3D |
|---|---|---|---|---|
| as tested (image first or middle) | 0.98 [0.96, 0.99] | 0.91 [0.88, 0.95] | 0.89 [0.84, 0.93] | 0.89 [0.86, 0.92] |
| plus the image in last position | 0.92 [0.90, 0.93] | 0.85 [0.81, 0.88] | 0.88 [0.84, 0.92] | 0.89 [0.86, 0.92] |
| focal length spread on the same groups | 0.91 [0.89, 0.94] | 0.81 [0.76, 0.85] | 0.81 [0.71, 0.88] | 0.76 [0.70, 0.83] |
| without any image in first position | 0.97 [0.95, 0.99] | 0.88 [0.83, 0.93] | 0.90 [0.85, 0.93] | 0.89 [0.86, 0.92] |

- With the last position included, the reverse pass is level with the focal length spread on TUM (+0.00 [-0.02, +0.03]) and slightly ahead on ETH3D (+0.04 [+0.00, +0.08]). The other scores need the images and were not computed for this case.
- Without any image in first position, all scores can be compared. For VGGT the reverse pass is still the best on both datasets. For π³ it is the best on ETH3D and level with the images-only baseline on TUM.
- For π³ the two runs differ by 0.01 to 0.04° only. This is the rounding of the computation, not the image order. It ranks the failures on both datasets, but it was only measured on an RTX 4090 in bf16 and may depend on the hardware and the precision.
- The implementation was checked with independent code from the stored poses (VGGT, ETH3D: 0.916 instead of 0.915; π³: 0.893 both). Shuffled labels give 0.50.

### Why do the matching-based scores fall?

This part was done after the main run to explain its result. It changes no number above.

- **`sfm_garden` has a large share.** Without this sequence the epipolar check reaches 0.79 for VGGT and 0.85 for π³, the latter as on TUM. In the garden, half of the matches or more still fit the wrong cameras within 1 px. Correct groups of other sequences, such as `desk_3`, do not reach a higher share.
- **Many groups get no score.** The check needs an image pair with at least 15 matches. In 256 of 994 groups (VGGT) and 233 (π³) there is none, most of them in `sofa_1`; on TUM these are 6 and 7 of 571. Such groups count as least reliable, as on TUM, although most of them are solved. In the clean groups, an image pair has 25 matches in the median, on TUM 194 (VGGT image size).

| VGGT, ETH3D | Groups | Failures | Epipolar check | Reverse pass |
|---|---|---|---|---|
| all | 994 | 277 | 0.72 [0.65, 0.78] | 0.91 [0.88, 0.95] |
| with an epipolar score | 738 | 175 | 0.78 [0.71, 0.85] | 0.88 [0.82, 0.92] |
| with an epipolar score, without `sfm_garden` | 620 | 93 | 0.92 [0.89, 0.95] | 0.96 [0.93, 0.98] |

  So where the epipolar check has enough matches and the garden is left out, it is as good as on TUM. For π³ this subset has only 7 failures, too few for a statement.
- **The dark images are not the reason.** `scripts/check_brightness.py` computes the matching-based scores again on brightened images (99th percentile of each image set to 255, at most 10×), with the same predicted cameras. The epipolar check stays at 0.73 instead of 0.72 (VGGT) and 0.66 instead of 0.64 (π³); the two-view reference and the images-only baseline get slightly worse. As a control, the unchanged images reproduce the stored scores for all 994 groups of both models.

### Files

| Path in `results/eth3d/` | Content |
|---|---|
| `manifests/` | group lists, check of the same-scene images |
| `<model>_<scenario>/` | errors, scores and `run.json` |
| `stability/<model>_<scenario>/` | reverse pass |
| `cameras/` | predicted cameras |
| `eval_<model>/` | `auroc.csv` (with intervals, also separately for `sfm_*` and the hall), `failures.csv` |
| `tum_same_scenarios_<model>/` | the same for TUM |
| `true_poses_<model>.csv` | matches against true and predicted cameras |
| `reverse_pass_check.txt` | reverse pass with the added image in last position |
| `brightness_<model>.csv` | matching-based scores on brightened images |
| `tum_reproduction.txt`, `environment.txt` | comparison of the repeated TUM run, package versions of the GPU box |
