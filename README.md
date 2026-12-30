# Factory Vision · Real-Time AI-Based Visual Defect Detection and Automated Sorting System

Factory Vision inspects bottles, hazelnuts and metal nuts in live camera feeds, photos and videos. The selected inspection profile scores each product. A separate routing policy uses that evidence to decide where the product should go on a virtual conveyor. The system records simulated exits. Physical sorting and the outcome of manual review remain unverified.

## Reproduce the thesis routing experiments

From the repository root, run this command with Python 3.9 or later. The replay uses the standard library and runs offline. You can skip camera setup and training.

```sh
python3 scripts/reproduce.py
```

On Windows, use `py -3 scripts/reproduce.py`. This one command verifies the dashboard simulations and all 1,500 routing comparisons. Each comparison uses the same products and timing across policies. The script checks summaries and individual simulated exits against saved records and exits with an error if they differ.

| REVIEW budget | Policies | Preset / recorded times | Saved results | Replay output |
|---|---|---|---|---|
| 5%, 10%, 20% | M1–M5 | 450 / 450 | [Standard](reproducibility/reference/) | `results/replay_m1_m5/` |
| 0%, 1% | M3–M5 | 300 / 300 | [Low capacity](reproducibility/reference/low_capacity/) | `results/low_capacity/` |

In **Experiment Comparison**, select **M3 · M4 · M5 — Time and capacity** to compare FV Academic at 0%, 1%, 5%, 10% and 20% REVIEW capacity. Preset runs use simulated processing times. Recorded runs reuse each product’s measured processing time, including the original M4 decision time, across policies. They do not measure M5 latency.

For example, the preset short-deadline run with 308 products, order 42 and a 10% budget gave M4 and M5 the same 30 available slots. M5 reduced false rejects from 37 to 2 and REVIEW arrivals from 30 to 4. Defect escapes increased from 1 to 2. These counts apply to that specific run.

See the [experiment guide](reproducibility/README.md) for table filters, variable definitions and scope. This is a decision replay from frozen scores. Camera inference and rebuilding the private calibration set require separate local assets.

## First camera launch

Use the latest `main` branch for the application. The [station-models-v1 release](https://github.com/denizg1/industrial-anomaly-detection/releases/tag/station-models-v1) hosts the inference data. Its automatic source archive predates the installer. From a new terminal, clone the repository once and enter the project directory.

```sh
git clone https://github.com/denizg1/industrial-anomaly-detection.git
cd industrial-anomaly-detection
```

Follow the platform instructions below. On a clean installation the first server start downloads two PatchCore feature banks from GitHub Releases and one shared ResNet-18 backbone from [PyTorch](https://download.pytorch.org/models/resnet18-f37072fd.pth), about 73 MB total. Wait for the local station URL. Choose Original MVTec, FV Camera, Hybrid or FV Fusion and select the product. No training dataset or private calibration photos are required for these four profiles.

- The installer checks file sizes and SHA-256 digests and caches verified files under `models/station-models-v1/`. Later launches reuse them offline. The installer sends no camera images or inspection logs. The published banks contain derived numerical features and inference metadata. See the release for attribution and non-commercial terms.
- Explicit model paths and existing recognized local models take precedence and skip automatic installation. Experimental shell and multi-scale variants require their own local artifacts.
- Append `--no-download` to the server command to prevent network downloads. If a download fails, the experiment dashboard remains available. Restore connectivity and restart without that flag to retry. The offline thesis replay runs independently.
- To train your own models, follow [Import MVTec AD](#import-mvtec-ad) and [Build PatchCore](#build-patchcore-and-run-the-four-strategy-experiment).

## Run on Apple Silicon macOS

From the project root, create a virtual environment and install the PatchCore dependencies once.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[patchcore]'
```

Start the station with the same command for all three categories. To restart it, press Ctrl+C in the terminal that is running it, then run the command again.

```sh
PYTHONPATH=src .venv/bin/python -m factory_vision.camera.server --port 8765
```

Open the local [camera station](http://127.0.0.1:8765/) or [experiment dashboard](http://127.0.0.1:8765/experiments). Model weights and datasets are stored locally. The dashboard can replay the included scores without model weights. **Synthetic demo** also works without saved scores. The camera station needs a local model to score images.

## Run on Windows with PowerShell

These commands use the project’s virtual environment. Run the first two lines once if you are setting up a fresh copy. Factory Vision launched successfully and analysed images on a Windows computer. The processing times in the thesis were measured on macOS.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[patchcore]"
.\.venv\Scripts\python.exe -m factory_vision.camera.server --port 8765
```

Open the same local URLs listed above. The setup and training examples below use macOS shell syntax. On Windows, use the virtual environment’s Python and executables in `.venv\Scripts`.

## Tests and synthetic CLI

Run these commands from the project root on macOS. The synthetic CLI runs independently of a trained model.

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
PYTHONPATH=src .venv/bin/python -m factory_vision.cli configs/synthetic_products.json
```

## Legacy synthetic CLI scenario and output

Each scenario supplies a `tau` threshold and a `delta` uncertainty radius for each category used in its records. Supported categories are `metal_nut`, `hazelnut`, and `bottle`. A record has a unique product ID, a category, an injection time, conveyor settings, and either a synthetic score or an explicit error. Identical observations may represent separate products when they have different IDs.

Both policies use the same records, in input order. Time is in seconds, distance in meters, and speed in meters per second. The available time is distance divided by speed. The required time is the sum of processing time, actuator delay, and safety margin. A decision at the deadline is on time.

- **Fixed threshold.** A score at or above `tau` yields REJECT. A lower score yields PASS. Deadline status is recorded for both routes.
- **Deadline-aware.** A score within `delta` of `tau`, including both boundaries, yields REVIEW. A missed deadline also yields REVIEW. Remaining scores use the fixed-threshold rule.
- **Input errors.** Both policies record invalid images and inference failures as REVIEW with the original error code. This is the shared fallback for products without scores.

Each result includes the input product, timing parameters, decision, reason, remaining and required time, the absolute decision deadline on the simulation clock, and whether the timing budget was met. `rejected_on_time` is true when the simulated policy issues a REJECT and the timing budget is met. JSON outputs represent decimals as strings to preserve their precision. REVIEW represents a simulated manual inspection route.

The sample scenarios use synthetic processing times.

## Image inspection and results panel

The station accepts live camera captures, JPEG and PNG images, and browser-supported videos. It scores the selected category locally and shows the deadline-aware decision alongside the fixed-threshold decision. Each inspection is logged in `results/inspections.sqlite3`, including errors. The panel displays the last 50 records, with totals across the log. **Download CSV** and **Download JSON** export all logged inspections. Captured RGB frames and their product IDs are stored under `results/captures/<product_id>/`.

The optional RGB baseline compares each RGB patch with its nearest neighbor. Images are resized to 128 × 128, split into 64 patches, and described by RGB means, standard deviations and absolute gradients. Each category has its own standardized bank of up to 2,048 patches from normal training images. The image score is the maximum nearest-neighbor distance over its patches. The threshold is the higher empirical 95th percentile of normal validation scores. The uncertainty radius is half the distance between the 90th and 95th percentiles. Calibration uses the frozen manifest and verifies source file hashes. The final-test images are reserved for evaluation.

```sh
.venv/bin/python -m pip install -e '.[analysis]'
.venv/bin/factory-vision-train data/mvtec_ad results/mvtec_ad_split.json
```

Open `http://127.0.0.1:8765` and choose a source, category and inspection model. The station requires an explicit model selection after every page load. For a camera, click **Start inspection** once. The station acquires frames until you click the red **Stop** button. For Bottle, Hazelnut and Metal Nut in the MVTec views, it locates the product and crops around it at a category-specific scale before scoring. The original camera frame is saved and shown with a red circle. **Open the crop scored by the model** displays the actual crop. Frames with too little sharp detail wait for another capture.

Enable **Use the original MVTec dataset** to score live or uploaded images with the PatchCore model trained on the original MVTec AD images and its own category thresholds. Choose **FV Camera** for general camera inspection, **Hybrid** for fracture analysis or **FV Fusion** for combined analysis when available. When using local training artifacts, the station looks for `patchcore.npz` alongside the configured model and in `models/`; use `--original-model` to point to another copy of the original artifact. The model is locked during a live inspection.

Select **English** in the header to use the labels in this guide. Turkish is also available. Both pages share the language preference and switch in place, keeping the current selections and displayed results. The station remembers camera settings within the tab. Choose an inspection profile after each reload to enable **Start inspection**.

Use a plain, contrasting background and leave a visible gap between products. Under **Photo / video file**, select a JPEG or PNG and click **Inspect image**. Every profile locates and crops each detected product before checking its category. **Reduce background influence (PatchCore)** additionally applies a foreground mask. A tightly framed bottle without a separate silhouette can use the full image, with a fitted rim mask when filtering is enabled. A failed category check produces an unscored REVIEW.

For Bottle inspection, point the camera straight down at the opening. Leave a visible strip of background around the complete rim. The station looks for a closed outline using local RGB contrast on plain light, dark and colored surfaces. If darker table edges are visible, it also looks for a continuous light sheet and estimates its tone locally. With diameter normalization enabled, the scorer reduces the contribution of background beyond the rim margin and keeps the original rim and interior pixels. Dark or patterned surfaces visible through clear glass can still influence the score. Stationary inspection skips outlines that touch the frame edge.

With **Hibrit kırık ve çatlak analizi (PatchCore)** enabled, the station centers the visible bottle mouth and normalizes its diameter before checking the rim for chips and cracks. A short radial break must show a dark gap between brighter flanks across six consecutive radii to contribute additional evidence. PatchCore weights local evidence in that ring. Defects elsewhere in the image may go undetected. A missing or poorly visible rim can prevent scoring. For hazelnuts, a local shape check distinguishes continuous narrow lines from compact shell openings at the strongest valley. Select **FV Camera** to use the general camera PatchCore profile.

Moving conveyors use **M5** by default. Select **M4** to compare the previous rule. M4 requests review for uncertainty or a missed primary deadline. M5 also considers the score, remaining time and free review slots. When review is unavailable, M5 can pass a low-risk product even after the first deadline. Check the recorded reasons, command and simulated exit separately.

The moving station offers 0%, 5%, 10% and 20% REVIEW budgets. At the default 10%, each uploaded video batch of 12 products has one slot and each live batch of 100 has ten. The counter resets at the next batch. A partial batch retains its initial allowance. An unscored product flagged for manual attention in the inspection log has a simulated ERROR exit and consumes no review slot.

Choose a browser-supported MP4, MOV or WebM file and click **Inspect video** to track products across the recording. Choose the on-screen travel direction for a moving conveyor. The browser samples at 30 intervals per second in video time and sends each sample with its timestamp. Moving video uses media timestamps for arrivals and the measured processing time of each crop for the serial worker. Upload and playback delays do not consume simulated belt time. Stationary video retains its 80 ms simulated processing slot.

Use **Stationary products** for multiple stationary parts of the selected category, or **Moving conveyor** for moving parts. The latter also requires the direction of travel. Click **Start inspection** to track and score each separated part once when its crop is complete and sharp enough. Keep the camera fixed and use **Save empty scene as reference** before products arrive if the background is busy. The preview shows the product ID beside its circle. The station reuses that score while the product stays in view.

Both modes offer **First usable frame** and **Fixed wait**. **Deadline-aware selection** is available only on the moving conveyor. Switching to stationary mode with that option selected resets the policy to **First usable frame**. The timed options compare up to three complete, sufficiently sharp crops over at most 240 ms. In stationary mode, each product gets a separate 250 ms decision budget starting when scoring starts. Frame collection and queue time are outside that budget. In moving mode, a partly entering product is tracked while it enters. Its timer starts when it clears the entry edge. The simulation maps the configured travel distance to the visible path from full entry to the opposite edge, accounting for the bounding box and travel direction. A product first seen partway along the path starts with a proportionally smaller budget. Position updates can shorten the deadline but cannot extend it. Products with the earliest deadlines take priority. The time shown at processing start already excludes frame collection and queue delays. Frame collection deducts actuator time, the safety margin and a serial processing slot per queued product. For live cameras each slot starts at 80 ms and grows when inference and record creation take longer. At the entrance, with a 250 ms travel budget, 30 ms actuator time and 10 ms safety margin, one product has up to 130 ms for frame collection and two simultaneous products have up to 50 ms. Deadline-aware selection uses the best available usable crop when the next frame would reach or exceed the cutoff. Fixed wait also makes this early choice when multiple moving products need processing slots. An unscoreable tracked product is recorded as REVIEW with its capture-quality reason and a blank score when the selected policy completes, tracking expires, or the operator stops the inspection. During stationary inspection the same position remains assigned until it is observed empty for over 750 ms. Save an empty reference for textured surfaces. During moving inspection the tracker can recover an identity within 750 ms when the position and travel direction match. A replacement in the same position inside the grace period may retain the previous identity.

For Metal Nut camera or video input, the timed modes offer **Prefer frames with less glare**. The option uses bright, nearly white pixels inside the product mask to rank frames. A frame with at least 8% near-saturated metal coverage is ineligible. If only such frames arrive before the collection limit, the record shows REVIEW and the glare reason. The initial 8% cutoff is a prototype setting. Toggle the option to compare the same video using identical model and timing settings. Evidence stores the measured fractions, and the selected image is passed to the existing model with its original pixels.

**Reduce background influence (PatchCore)** is available for compatible PatchCore profiles. For hybrid Bottle inspection, this setting attenuates distant background in the PatchCore input while keeping the aligned image intact for fracture geometry. Alignment runs in both filter modes. For Hazelnut, it refines the scoring mask to the visible shell within the detected region and keeps dark gaps between shell edges. Metal Nut localization requires a visible through-hole. It uses the bore to identify a long, one-sided extension with a soft boundary and reduce its contribution to the crop. Its scoring mask keeps a narrow band around the tabs and excludes patch centers inside the bore. For non-hybrid Bottle scoring, it uses the detected foreground and a margin around its outline. The red circle in the preview marks the tracked product. The score uses the crop and its saved mask.

Open a tracked inspection from **Inspection History** to see **Inspection decision record**. It stores the first eligible crop, the crop sent to the model, their timestamps and quality, the selection reason, the live score, and the start of the decision budget. **Play back the frames** steps through the two recorded crops. **Compare scoring on this record** scores both crops with the matching model and recorded thresholds, with and without the foreground mask when supported. Replay uses the recorded timing and creates no new inspection record.

For a belt trial, leave visible gaps between products and verify coverage at the intended speed. A product that leaves view during a long gap, crosses too far between frames, or overlaps another product may be missed or assigned a new ID. Tracking restarts when an inspection session restarts. Moving conveyor mode supports continuous camera frames and video uploads. For a photo with several separated products, the station creates one inspection per detected region in left-to-right order. Select a numbered result to see its marked image and crop. Photo inspections have independent processing budgets because there is no movement timeline. Industrial sensor-triggered captures use individual inspections.

For a cluttered setup, keep the camera fixed and click **Save empty scene as reference** with the product out of view before starting. Hold the product inside the frame with the rest of the scene still. Repeat the reference capture if the camera or lighting changes. Live captures with a detected product show the same circle in the result panel.

The server checks local camera calibrations, original PatchCore and the RGB baseline before loading the release profiles. Use `--model` to specify an artifact. The operator still selects a profile before inspection. The inspection log flags scoring errors for manual attention.

Operators can select a product category and open **Threshold settings** to change the decision threshold (τ) and REVIEW radius (δ). Press **Save** to apply the pair to subsequent inspections and **Restore calibrated values** to restore the model's defaults for that category. Overrides persist in the station's SQLite database and are keyed by model ID and category. Each inspection retains the values it used. Batch experiments continue to read the model artifact's frozen calibration.

The panel shows camera acquisition or upload time, model inference time, and decision time separately. Stationary products get a fresh budget at their processing turn. Moving products use the time left until their individual deadlines. Uploaded video uses media time for the simulated deadline and logs computer timings separately. Moving-conveyor defaults are 1 m/s speed, 0.25 m distance, 30 ms actuator delay, and 10 ms safety margin. Use `--speed-m-s`, `--distance-m`, `--actuator-ms`, and `--safety-ms` to change those settings. The stationary decision budget is 250 ms per product.

## Camera settings

The same station accepts iPhone, Android, and Basler area-scan sources. Within a capture directory, `frame.png` holds the RGB frame and `capture.json` contains its source, dimensions and save time.

### iPhone over Continuity Camera

Enable Continuity Camera on the iPhone, turn on Wi-Fi and Bluetooth on both devices, and use the same Apple Account on the iPhone and Mac. Mount and lock the iPhone near the Mac. Verify that macOS lists it as a camera. [Apple setup and requirements](https://support.apple.com/en-gb/102546)

On the Mac, open `http://127.0.0.1:8765` in a browser. Select **Webcam / linked phone**, click **Start preview**, allow camera access, and select your iPhone under **Available camera**. Select the product category and click **Start inspection**. The station records this input as `mac_camera`, which also supports the Mac's own browser-accessible camera.

### Android over local Wi-Fi

Connect the phone and Mac to the same local Wi-Fi network. For the offline presentation, use a local network with no internet uplink, disable mobile data on the phone, and leave cloud streaming disabled. Start the local server in IP Webcam and use the address shown on the phone. [IP Webcam on Google Play](https://play.google.com/store/apps/details?id=com.pas.webcam)

```sh
PYTHONPATH=src .venv/bin/python -m factory_vision.camera.server --port 8765 --android-url http://192.168.1.20:8080
```

Replace the example address with your phone's private IPv4 address and port. For IP Webcam the station requests `/shot.jpg` by default. A full local JPEG snapshot URL may be supplied in the same argument. Select **Android · Local Wi-Fi (IP Webcam)** for live preview and capture. The server retrieves frames directly from that address and serves the dashboard on localhost. In PowerShell, append the same flag to the Windows startup command.

### 2D area-scan camera and industrial PC

The industrial adapter uses **Basler pylon** with a Basler USB3 Vision or GigE Vision area-scan camera. Install pylon and confirm its utilities can see the camera. Install `pypylon` in the project's virtual environment. For USB3 Vision connect the camera to a USB 3 port. For GigE Vision use the industrial PC's Ethernet interface. [Basler pylon setup](https://docs.baslerweb.com/pylon-software-suite) · [pypylon installation](https://github.com/basler/pypylon#installation)

```sh
.venv/bin/python -m pip install pypylon
PYTHONPATH=src .venv/bin/python -m factory_vision.camera.server --port 8765 --industrial
```

Use the Windows virtual environment's Python for the same flags on PowerShell. Append `--industrial-trigger hardware --trigger-line Line1` for hardware triggering and set the line to the sensor input specified in the camera manual. Click **Start inspection** to arm capture. The station rearms after each analyzed frame or idle wait, and trigger pulses during this interval may be missed. Supply `--serial` when multiple cameras are connected. The Windows test did not cover the Basler integration. Testing with a physical Basler camera is still pending. [Basler trigger configuration](https://docs.baslerweb.com/pypylon-triggered-image-acquisition)

Combine `--android-url` and `--industrial` to make all three sources available in one station.

## Import MVTec AD

Download the Bottle, Hazelnut, and Metal Nut archives from the [official MVTec AD downloads page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads). Extract them into `data/mvtec_ad/` so that the `bottle`, `hazelnut`, and `metal_nut` directories sit directly under that root. Each contains the original `train/good`, `test/<defect_type>`, and `ground_truth/<defect_type>` layout.

Run the importer after completing the environment setup. The importer makes no network calls.

```sh
.venv/bin/factory-vision-data data/mvtec_ad --seed 42 --output results/mvtec_ad_split.json
```

The importer decodes each PNG, records its dimensions and original mode, and hashes its RGB pixels. Each record includes a stable product ID, a relative path, original and experimental splits, the ground-truth label, and the defect type. Available masks are checked for matching dimensions. The manifest includes counts by category, partition, and label. Resizing and backbone normalization belong to the model stage.

The split starts with MVTec AD's original normal training images. Within each category, exact RGB duplicates are grouped. Groups are ranked by SHA-256 of `<seed>:<category>:<rgb_sha256>`. The first 20% of groups rounded up are held out for validation, with at least one group remaining for training. All original test images are kept in `final_test`. The importer refuses to write a manifest if a path is duplicated or identical RGB pixels occur across partitions. This check detects exact duplicates.

Use `train` for model fitting and `validation` for threshold calibration. Normal-only validation can estimate false rejections among normal images. The final test set is reserved for defect recall and the final evaluation. Re-running the same command verifies that the saved manifest is byte-for-byte identical. A different result requires a new output path and leaves the original manifest intact.

## Build PatchCore and run the four-strategy experiment

This optional workflow trains a local model and evaluates M1–M4. For the full thesis comparison including M5, use [the offline replay](#reproduce-the-thesis-routing-experiments) above. Keep new training outputs separate from the saved reference inputs.

After installing the PatchCore dependencies, download the public ResNet-18 ImageNet weights once. Training, scoring, and replay run locally after setup. The trainer verifies the weights' SHA-256 and embeds them in the saved artifact.

```sh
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

Each output directory contains `summary.csv` with outcome-based rates and raw counts, `products.csv` with decisions, timings and actual outputs, `events.csv` with the virtual timeline, and `scores.json` with the shared scores, calibration and original host timings. Aggregate rates in the `all` rows use pooled counts. The `near_threshold` rows describe existing products inside the uncertainty band under the original global budget. Blank CSV rates and JSON `null` represent zero denominators.

Replay the experiment from stored scores without running inference:

```sh
.venv/bin/factory-vision-experiment data/mvtec_ad results/mvtec_ad_split.json \
  --replay-scores results/phase6_final/scores.json --output results/patchcore_replay
```

The RGB baseline remains available through `--model models/baseline.npz`. To explicitly load the original PatchCore model, append `--model models/patchcore.npz` to the station startup command.

In the local camera station, open **Experiment Comparison**. Select **MVTec AD · Final test** and a scenario to replay the saved final-test scores. Select a strategy and product to inspect the three sorting points and the final outlet. **Summary CSV** and **Full experiment JSON** download the comparison currently displayed. **Synthetic demo** is available without the dataset or model and has no measured latency values.

By default the panel reads `results/phase6_final/scores.json` when available and falls back to `results/phase4_patchcore/scores.json`. For another run, pass `--experiment-scores`, `--experiment-manifest` or `--experiment-config` to `factory-vision-camera`.

### Color-tolerant camera profile

The optional camera model covers Bottle, Hazelnut and Metal Nut. Version 2 builds separate patch banks from the original normal training images and four tone and lighting variants, including stronger warm and cool casts. It keeps 22% of the original saturation when training and scoring. The validation threshold uses the highest variant score per normal validation image. Camera thresholds are calibrated independently from the batch comparison. The previous camera profile still loads from `models/patchcore_camera_color.npz`.

```sh
.venv/bin/factory-vision-train-patchcore data/mvtec_ad results/mvtec_ad_split.json --color-robust
.venv/bin/factory-vision-camera --model models/patchcore_camera_color_v2.npz
```

The camera profile is intended for live trials. Its broader tone tolerance can also make some color defects harder to detect.

The optional Hazelnut camera calibration extends V2 with shell color variants derived from local camera crops. It changes the Hazelnut bank and its normal validation thresholds. The Bottle and Metal Nut banks are copied from V2.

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

The optional camera scene profile adds warm and cool synthetic backgrounds and soft shadows for all three categories. The augmentation estimates the background from border-connected pixels and keeps enclosed details such as the metal nut opening. Shadows change illumination while preserving geometry. The profile retains the existing camera banks, adds reference patches from normal training images, and recalibrates each category on the normal validation partition. This profile leaves the original PatchCore artifact available for batch comparisons.

```sh
.venv/bin/factory-vision-train-patchcore data/mvtec_ad results/mvtec_ad_split.json \
  --camera-scene-from models/patchcore_camera_hazelnut_palette.npz
.venv/bin/factory-vision-camera --model models/patchcore_camera_scene.npz
```

The optional Metal Nut camera palette adds two measured metal tones to the camera scene model. The detail-preserving palette changes the broad metal tone and retains local texture from the original pixels. Training and threshold calibration use the original training and validation partitions, respectively. The separate palette export preserves the original dataset and copies the defect masks used for evaluation.

```sh
PYTHONPATH=src .venv/bin/python -m factory_vision.vision.metal_nut_palette \
  data/mvtec_ad results/mvtec_ad_split.json data/mvtec_metal_nut_camera_palette_v2
.venv/bin/factory-vision-train-patchcore data/mvtec_ad results/mvtec_ad_split.json \
  --metal-nut-palette-from models/patchcore_camera_scene.npz
.venv/bin/factory-vision-camera --model models/patchcore_camera_metal_nut_palette.npz
```

The combined color and lighting profile covers Metal Nut, Hazelnut, and Bottle. It retains the existing camera bank, including the color palettes and background variants, and adds examples of dim, bright, and directional illumination. Validation uses its own normal images, with the previous camera profile's PASS boundary as an upper limit. The profile scores each image once. Saved empty-frame backgrounds are aligned to broad exposure or color changes estimated from the image border. Strong glare and underexposure can still obscure defects.

```sh
.venv/bin/factory-vision-train-patchcore data/mvtec_ad results/mvtec_ad_split.json \
  --camera-lighting-from models/patchcore_camera_metal_nut_palette.npz
```

For local Metal Nut camera adaptation, put the full capture IDs of sharp, visibly normal and complete nuts in a local JSON array. Use a separate array of normal captures to calibrate the threshold at the median score and reserve other captures for evaluation. The command rechecks localization and glare, adds masked patches to the combined color and lighting profile, and retains that profile's REVIEW margin. The threshold is provisional when only a few normal camera captures are available. Camera capture files, selection lists, and model artifacts stay local.

```sh
PYTHONPATH=src .venv/bin/python -m factory_vision.vision.camera_nut_training results/metal_nut_camera_training.json \
  --validation-captures results/metal_nut_camera_validation.json
```

The Bottle palette extends the combined camera model with synthetic green, amber and clearer glass tones. The pixelwise curves preserve image geometry and bright highlights. Only Bottle gains new reference patches. The profile fits them on MVTec training normals, calibrates on the separate normal validation partition, and caps the PASS boundary at the previous value. A test set from a real camera and bottle type is needed to measure transfer to that setup.

```sh
.venv/bin/factory-vision-train-patchcore data/mvtec_ad results/mvtec_ad_split.json \
  --bottle-palette-from models/patchcore_camera_nut_reference.npz
```

Use the standard station startup command to load the available camera profile. It loads the combined Bottle palette when available, followed by the local nut reference profile, the combined lighting profile, the Metal Nut camera palette, the original PatchCore model, and the RGB baseline. The combined camera palette enables **Hibrit kırık ve çatlak analizi (PatchCore)** for all three products. Select **FV Camera** to compare with the camera PatchCore profile. The original MVTec option bypasses hybrid scoring.

**FV Fusion** is an optional experimental station profile. Its camera branch uses the median PatchCore patch distance to estimate a broad appearance shift. The correction begins above the 95th percentile of validation medians. Its gain and cap are fitted separately by product and mask mode. The initial Hybrid weights are 55% for bottles, 50% for hazelnuts and 40% for metal nuts. Broad shifts increase reliance on geometry. Local residual peaks and dark spots restore camera weight. Geometric rejects are protected, and specific ambiguous cases retain the previous camera-only fallback. The raw scores from other models are unchanged.

To regenerate the six Fusion profiles, run `PYTHONPATH=src .venv/bin/python -B -m factory_vision.camera.fusion_calibration` with the local captures listed in `configs/fusion_development.json`, the camera model and the MVTec split. Calibration uses 165 normal MVTec validation images and 51 visually selected development captures (10 bottles, 17 hazelnuts and 24 nuts). Only paired, scorable observations enter the fit. Missing masks and protected rejects are excluded. The 95th percentile and maximum of validation scores set the reference bounds. Camera quantiles (80% and 95%) can increase each bound by up to 0.10 before imposing a minimum band of 0.02. Old fixed weights and 50/50 calibration entries are preserved. Separate frames can depict the same physical product.

The current Fusion compares the adaptive result with the fixed-weight score expressed on the adaptive decision band. It limits downward corrections when the camera and reference views differ. A metal nut is checked against two profiles of brightness around its bore, sampled at 27 radii and 96 angles. If the profile is uncertain, a strong fixed-weight reject cannot become PASS. Hazelnut checks use four radii across the whole shell to find dark areas with at least seven surrounding shell samples. The surface measurement only raises a decision when the camera score is above its central threshold. An atypical collar is evidence of a possible defect, not a predicted orientation label.

**Transfer limitations.** On the unfiltered external set of 519 damaged nuts, the previous adaptive version passed 328. With the current version 25 of these went to REJECT and 83 to REVIEW. The remaining 220 passed. Among 535 good nuts, false rejects increased from 82 to 111. The 23 flipped MVTec metal nuts changed from PASS to REJECT with both filter settings. These experiments reuse earlier test sets for regression checks. They do not establish performance on unseen production batches.

The experiment page includes separate filtered and unfiltered Fusion runs, breakdowns by defect label, station replays, video decisions and M1–M5 routing. The video test uses the first eligible frame. Recorded M1–M4 decisions use the measured time budget. Conveyor scenarios use prescribed service times and actual simulated exits. A REVIEW exit does not imply that an inspector completed a review.

Camera PatchCore profiles check each candidate against product references before anomaly scoring. A conflicting or uncertain category produces REVIEW with a blank score and no anomaly points. Detection may also fail earlier if the selected product is absent. The check uses the shared frozen ResNet-18 and the packaged `camera/category_references.npz`. It leaves the offline M1–M4 evaluation unchanged. It adds processing time and can abstain on unfamiliar views.

To rebuild the category references locally, run `PYTHONPATH=src .venv/bin/python -m factory_vision.camera.fit_category_guard` from the project root. This requires the local ResNet weights, MVTec training split and two wood-background development captures listed in `vision/metal_nut_palette.py`. The station can run using the packaged references without access to these images.

The hybrid profile runs the existing ResNet-18 extractor and category-specific PatchCore memory bank on every scorable part. Within the visible material it compares each patch distance to the median and 95th percentile for the current part. Local evidence is bounded, so uniformly high distances cannot trigger rejection on their own. No camera captures are added to the banks.

Each profile has separate thresholds for each product and background setting. Changing the filter reloads both the decision threshold and review margin. Manual overrides are scoped to the calibration version, model, filter and category. Reset restores that combination. Each new belt record stores the settings for both filter states so a replay can reproduce the comparison.

| Hybrid analysis | Filter off (τ ± δ) | Filter on (τ ± δ) |
| --- | --- | --- |
| Bottle mouth | 0.86427 ± 0.13072 | 0.88151 ± 0.12916 |
| Hazelnut shell | 0.88389 ± 0.23389 | 0.89652 ± 0.24652 |
| Metal nut face | 0.92375 ± 0.12375 | 0.93144 ± 0.13144 |

Run `.venv/bin/python -m factory_vision.camera.calibrate_profiles` from the project root to regenerate the packaged camera thresholds and the score logs in `results`. Restart the station after recalibration. The command checks model and image hashes against the split manifest. It uses only original normal validation images (42 bottles, 79 hazelnuts, 44 nuts). Unscorable frames are excluded and counted. The camera-only PatchCore profile also uses the existing held-out lighting and background transformation, taking one maximum score per source. The original PatchCore profile uses unmodified validation images. Equal measured quantiles can yield equal thresholds even though the two settings remain independent.

For PatchCore, τ is the 95th percentile and δ is half the gap to the 90th percentile. For hybrid detection, the lower review limit is the smaller of the 90th percentile and the previous pass limit. The upper limit is the larger of the highest normal score and the 95th percentile plus the previous review margin. The midpoint and half-width give τ and δ. The six hybrid settings are empirical operating points. Local camera pictures and labeled defect cases were used for development and checks, not as training samples in this calibration.

The deadline-aware policy passes scores below the band and rejects above it when on time. The scores are empirical, not probabilities. Use a centered single product with its entire outline visible. The background filter is optional in hybrid mode. When enabled, PatchCore receives a softened background outside the detected silhouette or the aligned bottle rim. The local fracture detector still uses the original pixels. File uploads with a rectangular frame are cropped automatically. For an already cropped square image the model can estimate its own mask. The model ID keeps threshold overrides separate from prior profiles.

These settings were developed using local captures and MVTec examples. Validate with independent labeled images before production use. Surface marks, holes and bent tabs can resemble fractures. Very fine, low-contrast, edge-only or hidden damage can be missed. MVTec metal_nut has no labeled crack class. Synthetic lines test sensitivity only. The older aligned bottle bank is optional for offline comparisons.

An explicit `--model` selects a starting artifact. The **Use the original MVTec dataset** option selects the original PatchCore model. The experiment dashboard continues to use the separate frozen score snapshot.

## Experimental FV Camera V2

V2 is opt-in. It affects standalone FV Camera for all three products. Start in the project root and turn off original MVTec, Fusion and hybrid fracture scoring in the station.

```sh
PYTHONPATH=src .venv/bin/python -m factory_vision.camera.server --camera-v2 224 --camera-v2-mode joint_camera
PYTHONPATH=src .venv/bin/python -m factory_vision.camera.server --camera-v2 384 --camera-v2-mode multi_camera
```

Run one command at a time. Omit both flags to restore normal startup. The shell-camera option is mutually exclusive with V2.

| Mode | Patch representation | Reference regions per category |
|---|---|---|
| joint | ResNet18 layers 2 and 3 concatenated | 2,048 MVTec |
| joint_camera | Same joint features | 1,536 MVTec and 512 camera |
| multi | Separate distances from layers 1, 2 and 3 | 2,048 MVTec |
| multi_camera (V2 default) | Same separate distances | 1,536 MVTec and 512 camera |

The three maps share a spatial grid. Each layer is divided by the 95th percentile of its peak distance on normal validation images. The scorer averages normalized distances at each location, then takes the peak. Each category, resolution, mask setting and variant has its own validation thresholds. Score magnitude cannot be compared directly between variants.

To regenerate both local V2 files, supply the original camera artifact, MVTec images and split manifest, and the development captures named by `configs/fusion_development.json`. Keep these captures separate from camera tests. The captures and binaries are local and excluded from version control.

```sh
PYTHONPATH=src .venv/bin/python -m factory_vision.camera.fit_multiscale
```

This writes `models/fv_camera_v2_224.npz` and `models/fv_camera_v2_384.npz`. Rebuilding replaces these two experimental artifacts. V2 has no effect on the saved experiment dashboard, existing camera artifacts or Fusion calibration.

## Metal Nut upgrade

Run the offline upgrade against the original RGB model, or use the generated `models/metal_nut_v2.npz` artifact.

```sh
.venv/bin/factory-vision-metal-nut data/mvtec_ad results/mvtec_ad_split.json
.venv/bin/factory-vision-camera --model models/metal_nut_v2.npz
```

The upgrade samples the part in polar coordinates at 256 × 256 to reduce sensitivity to rotation. It compares radial shape and local texture against normal training images. Bottle and Hazelnut retain their original banks and thresholds. The baseline artifact is retained separately.

Using seed 1783, Metal Nut validation RGB groups are assigned to normal calibration, synthetic development, and synthetic holdout. The development set contains normal images plus deterministic scratch, discoloration, and edge-notch variants. Each candidate is calibrated on normal calibration images and ranked by development balanced accuracy, with AUROC as the tie-breaker. The selected variant and threshold are saved before scoring the synthetic holdout. The baseline is recalibrated on the same normal calibration subset for the synthetic comparison.

To compare decision strategies using this optional model, use a fresh output path.

```sh
.venv/bin/factory-vision-experiment data/mvtec_ad results/mvtec_ad_split.json \
  --model models/metal_nut_v2.npz --output results/metal_nut_v2_experiment
```

## Data and privacy

Store datasets, model weights, and inspection data in `data/`, `models/`, and `results/`. Git ignores local datasets, weights and inspection records. The replay includes three explicit exceptions under `results/` — `mvtec_ad_split.json`, `phase6_final/scores.json` and `literature_comparison/validation_scores.csv`. Keep these files together with `reproducibility/` and `configs/m5_policy.json` when sharing the study. Private camera captures are unnecessary for replay.

MVTec Software GmbH releases MVTec AD under CC BY-NC-SA 4.0. Review the dataset and dependency licenses before commercial use. [MVTec AD license and attribution](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
