# Factory Vision · Real-Time Visual Defect Detection and Automated Product Sorting System

This software-only capstone compares four decision strategies on local PatchCore scores from MVTec AD. A virtual three-point conveyor models deadlines, limited REVIEW capacity and fallback REJECT. The academic experiment, its score replay, and the dashboard run locally after setup.

## Run on Apple Silicon macOS

Open Terminal in the project directory. The final macOS run used Python 3.9.6. Create an environment and follow the PatchCore setup below if starting from a fresh copy.

```sh
python3 -m venv .venv
```

With dependencies installed, run the tests and launch the local station.

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/factory-vision-camera
```

Open the local [experiment dashboard](http://127.0.0.1:8765/experiments) or the [camera station](http://127.0.0.1:8765/). The commands below run the lightweight legacy synthetic CLI directly from source.

```sh
python3 --version
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m factory_vision.cli configs/synthetic_products.json
PYTHONPATH=src python3 -m factory_vision.cli configs/synthetic_products.json --output results/paired.json
```

You can also install the package in a virtual environment with `python -m pip install .` and use the `factory-vision` command. An offline installation requires the build tools in `pyproject.toml` to be available locally. Running directly from source uses the commands above and requires only Python.

Windows compatibility testing is pending. On PowerShell, the equivalent source commands are below.

```powershell
$env:PYTHONPATH = "src"
py -m unittest discover -s tests -v
py -m factory_vision.cli configs/synthetic_products.json --output results/paired.json
```

## Legacy synthetic CLI scenario and output

Each scenario supplies a `tau` threshold and a `delta` uncertainty radius for each category used in its records. Supported categories are `metal_nut`, `hazelnut`, and `bottle`. A record has a unique product ID, a category, an injection time, conveyor settings, and either a synthetic score or an explicit error. Identical observations may represent separate products when they have different IDs.

Both policies use the same records, in input order. Time is in seconds, distance in meters, and speed in meters per second. The available time is distance divided by speed. The required time is the sum of processing time, actuator delay, and safety margin. A decision at the deadline is on time.

- **Fixed threshold.** A score at or above `tau` yields REJECT. A lower score yields PASS. Deadline status is recorded for both routes.
- **Deadline-aware.** A score within `delta` of `tau`, including both boundaries, yields REVIEW. A missed deadline also yields REVIEW. Remaining scores use the fixed-threshold rule.
- **Input errors.** Both policies record invalid images and inference failures as REVIEW with the original error code. This is the shared fallback for products without scores.

Each result includes the input product, timing parameters, decision, reason, remaining and required time, the absolute decision deadline on the simulation clock, and whether the timing budget was met. `rejected_on_time` is true when the simulated policy issues a REJECT and the timing budget is met. JSON outputs represent decimals as strings to preserve their precision. REVIEW represents a simulated manual inspection route.

The sample scenarios use synthetic processing times. On the final 308-image MVTec benchmark, M4 averaged **39.70 ms** from bytes in memory to decision and **40.20 ms** from local file input through SHA-256 verification and decision. These Mac measurements exclude camera acquisition and virtual routing.

## Image inspection and results panel

The station accepts live camera captures and JPEG or PNG uploads. It scores the selected category on the Mac or industrial PC, runs both decision policies on the same score, and shows the deadline-aware decision with the fixed-threshold decision alongside it. Each inspection is logged in `results/inspections.sqlite3`, including errors. The panel displays the last 50 records, with totals across the log. **Download CSV** and **Download JSON** export all logged inspections. Captured RGB frames and their product IDs are stored under `results/captures/<product_id>/`.

The first model is an RGB patch nearest-neighbor baseline. Images are resized to 128 × 128, split into 64 patches, and described by RGB means, standard deviations and absolute gradients. Each category has its own standardized bank of up to 2,048 patches from normal training images. The image score is the maximum nearest-neighbor distance over its patches. The threshold is the higher empirical 95th percentile of normal validation scores. The uncertainty radius is half the distance between the 90th and 95th percentiles. Calibration uses the frozen manifest and verifies source file hashes. The final-test images are reserved for evaluation.

```sh
.venv/bin/python -m pip install '.[analysis]'
.venv/bin/factory-vision-train data/mvtec_ad results/mvtec_ad_split.json
.venv/bin/factory-vision-camera
```

Open `http://127.0.0.1:8765` and choose a source and category. For a camera, click **Start inspection** once. The station acquires frames until you click the red **Stop** button. For Bottle, Hazelnut and Metal Nut in the MVTec views, it locates the product and crops around it at a category-specific scale before scoring. The original camera frame is saved and shown with a red circle. **Open the crop scored by the model** displays the actual crop. Frames with too little sharp detail wait for another capture. The CAD assembly and M14 side-view profiles score the original crop supplied by their camera setup.

Enable **Use the original MVTec dataset** to score live or uploaded images with the PatchCore model trained on the original MVTec AD images and its own category thresholds. Clearing the checkbox selects the model supplied at server startup. The station looks for `patchcore.npz` alongside the configured model and in `models/`; use `--original-model` to point to another copy of the original artifact. The selection is saved for the current browser tab and is locked during a live inspection.

Select **English** in the header to use the labels in this guide. Turkish is also available. Both pages share the language preference and switch in place, keeping the current selections and displayed results. The station also remembers camera options within the browser tab when reloaded.

Use a plain, contrasting background and leave a visible gap between products. For an existing image, select the file and click **Inspect image** to score the supplied image directly.

Use **Stationary products** for multiple stationary parts of the selected category, or **Moving conveyor** for moving parts. The latter also requires the direction of travel. Click **Start inspection** to track and score each separated part once when its crop is complete and sharp enough. Keep the camera fixed and use **Save empty scene as reference** before products arrive if the background is busy. The preview shows the product ID beside its circle. The station reuses that score while the product stays in view.

In both modes, **Frame selection** offers **First usable frame**, **Fixed wait**, and **Deadline-aware selection**. The timed options compare up to three complete, sufficiently sharp crops. Their collection limit is the earlier of 240 ms or the deadline after deducting actuator time, the safety margin, and a serial processing slot per queued product. Each processing slot starts at 80 ms and increases if observed inference and record creation take longer. For a 250 ms travel budget, a 30 ms actuator time and a 10 ms safety margin, up to 130 ms remains for one product or 50 ms for two simultaneous products. The record shows the calculated limit and reserve. The adaptive mode can stop sooner if another frame is unlikely to arrive before the limit. If no eligible crop arrives in time, the timed options save the available image as REVIEW with a capture-quality reason and a blank anomaly score. The first-usable-frame mode waits for an eligible frame.

**Reduce background influence (PatchCore)** is available for PatchCore in both modes. For Hazelnut, it refines the scoring mask to the visible shell within the detected region and keeps dark gaps between shell edges. For other categories it uses the detected foreground and a margin around its outline. The red circle in the preview marks the tracked product. The score uses the crop and its saved mask.

Open a tracked inspection from **Inspection History** to see **Inspection decision record**. It stores the first eligible crop, the crop sent to the model, their timestamps and quality, the selection reason, the live score and the simulated time budget. **Play back the frames** steps through the two recorded crops. **Compare scoring on this record** scores both crops with the recorded model and thresholds, with and without the foreground mask when supported. Replay uses the same recorded inference duration for its timing comparison and does not create a second inspection record.

For a belt trial, leave visible gaps between products and verify coverage at the intended speed. A product that leaves view during a long gap, crosses too far between frames, or overlaps another product may be missed or assigned a new ID. Tracking restarts when an inspection session restarts. The software belt mode uses continuous camera frames and is unavailable for file uploads and industrial sensor-triggered capture.

For a cluttered setup, keep the camera fixed and click **Save empty scene as reference** with the product out of view before starting. Hold the product inside the frame with the rest of the scene still. Repeat the reference capture if the camera or lighting changes. Live captures with a detected product show the same circle in the result panel.

Model training is required once for a new checkout. The station automatically loads `models/baseline.npz` when present, or loads the artifact given with `--model`. If the model is unavailable or scoring fails, the record is routed to REVIEW with the error code.

Operators can select a product category and open **Threshold settings** to change the decision threshold (τ) and REVIEW radius (δ). Press **Save** to apply the pair to subsequent inspections and **Restore calibrated values** to restore the model's defaults for that category. Overrides persist in the station's SQLite database and are keyed by model ID and category. Each inspection retains the values it used. Batch experiments continue to read the model artifact's frozen calibration.

The panel reports camera acquisition or upload time separately from model inference and the time from frame receipt to AI decision. The timing policy uses a simulated conveyor. Defaults are 1 m/s speed, 0.25 m distance, 30 ms actuator delay and 10 ms safety margin. They can be changed with `--speed-m-s`, `--distance-m`, `--actuator-ms`, and `--safety-ms`. Phone and factory images have their own lighting and viewpoints. Validate the model and thresholds against images from the intended camera setup before judging live detection accuracy.

## Camera settings

The same station accepts iPhone, Android, and Basler area-scan sources. Within a capture directory, `frame.png` holds the RGB frame and `capture.json` contains its source, dimensions and save time.

### iPhone over Continuity Camera

Enable Continuity Camera on the iPhone, turn on Wi-Fi and Bluetooth on both devices, and use the same Apple Account on the iPhone and Mac. Mount and lock the iPhone near the Mac. Verify that macOS lists it as a camera. [Apple setup and requirements](https://support.apple.com/en-gb/102546)

```sh
.venv/bin/factory-vision-camera
```

On the Mac, open `http://127.0.0.1:8765` in a browser. Select **Device camera (webcam or linked phone)**, click **Start preview**, allow camera access, and select your iPhone under **Available camera**. Select the product category and click **Start inspection**. The station records this input as `mac_camera`, which also supports the Mac's own browser-accessible camera.

### Android over local Wi-Fi

Connect the phone and Mac to the same local Wi-Fi network. For the offline presentation, use a local network with no internet uplink, disable mobile data on the phone, and leave cloud streaming disabled. Start the local server in IP Webcam and use the address shown on the phone. [IP Webcam on Google Play](https://play.google.com/store/apps/details?id=com.pas.webcam)

```sh
.venv/bin/factory-vision-camera --android-url http://192.168.1.20:8080
```

Replace the example address with your phone's private IPv4 address and port. For IP Webcam the station requests `/shot.jpg` by default. A full local JPEG snapshot URL may be supplied in the same argument. Select **Android · Local Wi-Fi (IP Webcam)** for live preview and capture. The server retrieves frames directly from that address and stays bound to Mac loopback.

### 2D area-scan camera and industrial PC

The industrial adapter uses **Basler pylon** with a Basler USB3 Vision or GigE Vision area-scan camera. Install the appropriate pylon software on the target computer and confirm the camera is visible in its utilities. Then install the station, `pypylon`, and `numpy` in that computer's Python environment. For USB3 Vision connect the camera to a USB 3 port. For GigE Vision use the industrial PC's Ethernet interface. [Basler pylon setup](https://docs.baslerweb.com/pylon-software-suite) · [pypylon installation](https://github.com/basler/pypylon#installation)

```sh
factory-vision-camera --industrial
factory-vision-camera --industrial --industrial-trigger hardware --trigger-line Line1
```

In software trigger and free-run modes, **Start inspection** regularly acquires new frames. In hardware mode, connect the product sensor to a camera-compatible input following the camera's I/O manual. Click **Start inspection** once to arm the first capture. The station rearms automatically after each analyzed frame or idle wait. Trigger pulses during the processing and rearming interval may be missed. The default trigger line is `Line1`. Set `--trigger-line` to the connected input and supply `--serial` when multiple cameras are connected. Windows and physical-device testing are pending. [Basler trigger configuration](https://docs.baslerweb.com/pypylon-triggered-image-acquisition)

Combine `--android-url` and `--industrial` to make all three sources available in one station.

## Import MVTec AD

Download the Bottle, Hazelnut, and Metal Nut archives from the [official MVTec AD downloads page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads). Extract them into `data/mvtec_ad/` so that the `bottle`, `hazelnut`, and `metal_nut` directories sit directly under that root. Each contains the original `train/good`, `test/<defect_type>`, and `ground_truth/<defect_type>` layout.

Install the optional image decoder once, then run the importer locally. The install can also use a local wheel cache. The importer makes no network calls.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install '.[data]'
.venv/bin/factory-vision-data data/mvtec_ad --seed 42 --output results/mvtec_ad_split.json
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

The importer decodes each PNG, records its dimensions and original mode, and hashes its RGB pixels. Each record includes a stable product ID, a relative path, original and experimental splits, the ground-truth label, and the defect type. Available masks are checked for matching dimensions. The manifest includes counts by category, partition, and label. Resizing and backbone normalization belong to the model stage.

The split starts with MVTec AD's original normal training images. Within each category, exact RGB duplicates are grouped. Groups are ranked by SHA-256 of `<seed>:<category>:<rgb_sha256>`. The first 20% of groups rounded up are held out for validation, with at least one group remaining for training. All original test images are kept in `final_test`. The importer refuses to write a manifest if a path is duplicated or identical RGB pixels occur across partitions. This check detects exact duplicates.

Use `train` for model fitting and `validation` for threshold calibration. Normal-only validation can estimate false rejections among normal images. The final test set is reserved for defect recall and the final evaluation. Re-running the same command verifies that the saved manifest is byte-for-byte identical. A different result requires a new output path and leaves the original manifest intact.

## Build PatchCore and run the four-strategy experiment

Install the optional PatchCore dependencies and obtain the public ResNet-18 ImageNet weights once. Training, scoring and replay run locally after setup. The trainer verifies the weights' SHA-256 and embeds them in the saved artifact.

```sh
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e '.[patchcore]'
mkdir -p models
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o models/resnet18-f37072fd.pth
.venv/bin/factory-vision-train-patchcore data/mvtec_ad results/mvtec_ad_split.json
```

The CPU implementation uses ResNet-18 layers 2 and 3, local 3×3 pooling, and a 1,024-patch greedy coreset per category. The score is the largest distance to a patch's nearest normal reference. For each category the normal validation P95 sets `tau`, and half the gap between P95 and P90 sets `delta`. [PatchCore paper](https://arxiv.org/abs/2106.08265) · [Torchvision ResNet-18 weights and preprocessing](https://docs.pytorch.org/vision/0.23/models/generated/torchvision.models.resnet18.html)

```sh
.venv/bin/factory-vision-experiment data/mvtec_ad results/mvtec_ad_split.json \
  --model models/patchcore.npz --config configs/conveyor_experiment.json \
  --output results/patchcore_ablation
```

Choose a fresh output directory for each run. The runner checks the model's manifest fingerprint and the hash of every image it reads. It warms up on up to three normal validation images per category and scores each final-test image once. The host decision measurement starts with image bytes in memory and adds the measured evaluation time of each strategy to the shared decode and score time. File reading and simulated queue delays are recorded separately.

The default configuration runs nominal, tight-deadline and increased-processing scenarios at 5%, 10%, and 20% REVIEW capacity with seed 42. The same product order, scores and simulated timing trace are reused across M1–M4 and all capacities within each timing scenario. The primary point handles REJECT. The second point handles REVIEW using a budget of `floor(N × review_capacity_ratio)` per strategy. If REVIEW capacity is full or its command is late, the third point attempts fallback REJECT. A late primary REJECT or late fallback reaches the normal outlet.

Each output directory contains `summary.csv` with outcome-based rates and raw counts, `products.csv` with decisions, timings and actual outputs, `events.csv` with the virtual timeline, `report.json` with the run metadata, and `scores.json` with the shared scores, calibration and original host timings. Aggregate rates in the `all` rows use pooled counts. The `near_threshold` rows describe existing products inside the uncertainty band under the original global budget. Blank CSV rates and JSON `null` represent zero denominators.

Replay the experiment from stored scores without running inference:

```sh
.venv/bin/factory-vision-experiment data/mvtec_ad results/mvtec_ad_split.json \
  --replay-scores results/phase6_final/scores.json --output results/patchcore_replay
```

The RGB baseline remains available through `--model models/baseline.npz`. To use PatchCore in the camera station, pass `--model models/patchcore.npz` to its existing command.

### Color-tolerant camera profile

The optional camera model covers Bottle, Hazelnut and Metal Nut. Version 2 builds separate patch banks from the original normal training images and four tone and lighting variants, including stronger warm and cool casts. It keeps 22% of the original saturation when training and scoring. The validation threshold uses the highest variant score per normal validation image. Model-specific thresholds remain independent from the academic experiment. The previous camera profile still loads from `models/patchcore_camera_color.npz`.

```sh
.venv/bin/factory-vision-train-patchcore data/mvtec_ad results/mvtec_ad_split.json --color-robust
.venv/bin/factory-vision-camera --model models/patchcore_camera_color_v2.npz
```

The camera profile is intended for live trials. Its broader tone tolerance can also make some color defects harder to detect.

The optional Hazelnut camera calibration extends V2 with reference images rendered at two strengths of the cast measured in four camera frames. The shell RGB medians were (134, 74, 58) from 79 normal MVTec validation images and (192.5, 115.5, 23) from four unobstructed camera crops. The frame containing an arm was excluded. Calibration changes the Hazelnut bank and its normal validation thresholds. The Bottle and Metal Nut banks are copied from V2.

```sh
.venv/bin/factory-vision-train-patchcore data/mvtec_ad results/mvtec_ad_split.json \
  --hazelnut-camera-from models/patchcore_camera_color_v2.npz
.venv/bin/factory-vision-camera --model models/patchcore_camera_hazelnut.npz
```

The shell palette copy applies a darker orange-brown camera tone to the original Hazelnut images. It uses a pixelwise color transform, preserving image geometry and copying the original defect masks and license. The dedicated camera model adds recolored normal training patches and calibrates its thresholds on the separate normal validation partition. Recolored final-test normals and defects are for evaluation.

```sh
PYTHONPATH=src .venv/bin/python -m factory_vision.vision.hazelnut_palette \
  data/mvtec_ad results/mvtec_ad_split.json data/mvtec_hazelnut_camera_palette
.venv/bin/factory-vision-train-patchcore data/mvtec_ad results/mvtec_ad_split.json \
  --hazelnut-palette-from models/patchcore_camera_hazelnut.npz
.venv/bin/factory-vision-camera --model models/patchcore_camera_hazelnut_palette.npz
```

The optional camera scene profile adds warm and cool synthetic backgrounds and soft shadows for all three categories. The augmentation estimates the background from border-connected pixels and keeps enclosed details such as the metal nut opening. Shadows change illumination while preserving geometry. The profile retains the existing camera banks, adds reference patches from normal training images, and recalibrates each category on the normal validation partition. The academic PatchCore artifact is separate.

```sh
.venv/bin/factory-vision-train-patchcore data/mvtec_ad results/mvtec_ad_split.json \
  --camera-scene-from models/patchcore_camera_hazelnut_palette.npz
.venv/bin/factory-vision-camera --model models/patchcore_camera_scene.npz
```

In the local camera station, open **Experiment Comparison**. Select **MVTec AD · Final test** and a scenario to replay the saved final-test scores. Select a strategy and product to inspect the three sorting points and the final outlet. **Summary CSV** and **Full experiment JSON** download the comparison currently displayed. **Synthetic demo** is available without the dataset or model and has no measured latency values.

By default the panel reads `results/phase6_final/scores.json` when available and falls back to `results/phase4_patchcore/scores.json`. For another run, pass `--experiment-scores`, `--experiment-manifest` or `--experiment-config` to `factory-vision-camera`.

## Metal Nut upgrade

Run the offline upgrade against the original RGB model, or use the generated `models/metal_nut_v2.npz` artifact.

```sh
.venv/bin/factory-vision-metal-nut data/mvtec_ad results/mvtec_ad_split.json
.venv/bin/factory-vision-camera --model models/metal_nut_v2.npz
```

The upgrade samples the part in polar coordinates at 256 × 256 to reduce sensitivity to rotation. It compares radial shape and local texture against normal training images. Bottle and Hazelnut retain their original banks and thresholds. The baseline artifact is retained separately.

Using seed 1783, Metal Nut validation RGB groups are assigned to normal calibration, synthetic development, and synthetic holdout. The development set contains normal images plus deterministic scratch, discoloration, and edge-notch variants. Each candidate is calibrated on normal calibration images and ranked by development balanced accuracy, with AUROC as the tie-breaker. The selected variant and threshold are saved before scoring the synthetic holdout. The baseline is recalibrated on the same normal calibration subset for the synthetic comparison.

`results/metal_nut_development.json` contains split membership, candidate metrics and the held-out synthetic results. Synthetic defects approximate selected appearances and establish a controlled comparison. The separate `results/metal_nut_v2_experiment/` replays the frozen MVTec final test with the selected model. The earlier baseline aggregate was already known when deciding to upgrade Metal Nut, so that replay is a retrospective comparison. Independent confirmation on real defects needs fresh images.

```sh
.venv/bin/factory-vision-experiment data/mvtec_ad results/mvtec_ad_split.json \
  --model models/metal_nut_v2.npz --output results/metal_nut_v2_experiment
```

Use a fresh output path to rerun an experiment.

## External photo archive check

The CAD-SD transfer check reads the authors' published ZIP and compares the original and upgraded Metal Nut models at their saved thresholds. It evaluates the normal, scratch, and paint images in the archive's test split. The original labels describe the whole screw-and-nut assembly. This archive includes a different geometry and background from MVTec Metal Nut. The result describes transfer to that setup.

```sh
PYTHONPATH=src .venv/bin/python -m factory_vision.vision.archive_check \
  data/downloads/cad_sd.zip results/mvtec_ad_split.json \
  --output results/metal_nut_archive
```

The runner verifies there are no exact RGB matches in the MVTec manifest and retains one copy of each identical same-label frame. The JSON report lists excluded duplicates, class counts, frozen thresholds, archive and model hashes, and per-model metrics. [CAD-SD public archive and labels](https://github.com/IshidaKengo/Co-occurrence-Anomaly-Detection-Screw-Dataset) · [Ishida et al., IEEE Access, 2023](https://doi.org/10.1109/ACCESS.2023.3234745)

A second check in `results/m14_published_examples/` scores the eight labeled side-view nut photos published in Figure 2 of Kaur et al. The report preserves the source PDF hash, page rendering resolution, crop coordinates, and frozen thresholds. This is a small illustrative sample. Sample selection and the identities of the photographed parts are unknown. [Kaur et al., 2022](https://arxiv.org/abs/2207.10992)

## Profiles for other fastener views

Use the CAD-SD assembly profile for a dark screw-and-nut assembly photographed on a light background. The profile aligns the elongated silhouette before scoring red surface marks and bright local marks. It fits normal training images and calibrates the threshold on a seeded normal subset, with exact duplicates grouped before the split. The comparison on the previously examined archive test set is retrospective.

The M14 side-view preview uses the four published normal side views as references. Its review band is estimated from leave-one-out normal scores. The four published defective examples were scored afterward. The tiny figure sample provides a preliminary result. Estimating false rejections requires a new normal test set for this camera view.

```sh
.venv/bin/factory-vision-fit-archives data/downloads/cad_sd.zip \
  data/downloads/m14_kaur_2207.10992.pdf results/m14_published_examples/report.json
.venv/bin/factory-vision-camera --port 8767 --model models/metal_nut_cad_sd.npz
.venv/bin/factory-vision-camera --port 8768 --model models/metal_nut_m14_preview.npz
```

The M14 training command uses Poppler's `pdftoppm` to reconstruct the published crops. For either panel, choose **Metal Nut** and upload an image from the matching view. Each profile has separate threshold settings and an independent model ID in the inspection history. `results/fastener_archive_adaptation/` contains both comparisons and their sample-level scores.

## Data and privacy

Store datasets, model weights, and generated reports in the ignored `data/`, `models/`, and `results/` directories. MVTec Software GmbH releases MVTec AD under CC BY-NC-SA 4.0. The project uses it for academic research. Commercial work requires appropriately licensed or customer-owned data and a review of dependencies and model weights. [MVTec AD license and attribution](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
