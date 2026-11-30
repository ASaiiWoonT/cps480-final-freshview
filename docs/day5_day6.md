# Days 5–6 · Banana condition baseline

## Use the saved model

Team Member 1 trained the banana classifier. Team Member 2 can now call the [single-photo interface](interface_contract.md) on CPU or GPU. After the Day 6 changes are pushed, bring them into your own app branch by committing your in-progress work there, running `git fetch origin`, then `git merge origin/feature/data-model`. If you are creating the app branch for the first time, you can start it from `origin/feature/data-model` instead.

Get the exact trained file from Team Member 1 through your team's file-sharing channel and place it at `models/banana_condition.pt` in your clone. It is 13.6 MB and Git ignores it. The following commands verify the file against the tracked training record, prepare the public YOLO weights, and load the classifier on CPU. Run them from the project root with the environment active.

```bash
python -c "import hashlib,json,pathlib; p=pathlib.Path('models/banana_condition.pt'); assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(pathlib.Path('results/day6/training.json').read_text())['checkpoint_sha256'], 'Checkpoint differs from the training record'"
python scripts/test_yolo.py --device cpu
python -c "from src.classifier import ConditionClassifier; print(ConditionClassifier(device='cpu').labels)"
```

The output labels are `apparently_fresh` and `visible_spoilage`. The app can reuse one detector and classifier for all uploads. Both models run locally once the files are present. No training dataset is required for inference.

To exercise the same pipeline from a terminal, pass a JPEG or PNG of one banana. The result includes the status, the two probabilities on success, and a reason if the detector declined the photo.

```bash
python scripts/evaluate.py --device cpu --image "/path/to/your/banana.jpg"
```

## Day 5 training

We used 129 prepared Mendeley photos (42 apparently fresh and 87 visibly spoiled) to fine-tune a pretrained ConvNeXt V2 Atto. The Day 3 split keeps capture sessions together. Inputs retain the full oriented photo, resized and padded in gray to 224 × 224, with the pretrained model's channel normalization. Training used random horizontal flips, inverse-frequency weighted cross-entropy, AdamW, learning rate 0.0001, weight decay 0.01, batch size 16 and seed 42.

We trained the output head alone for 10 epochs, then repeated the experiment from the same pretrained starting point with the head and final backbone stage trainable. Both reached validation macro F1 of 1.00. Lower unweighted validation loss broke the tie and selected the final-stage model at epoch 10 (loss 0.000092). The training script preserves the previous checkpoint until the new comparison finishes. Epoch-level training and validation accuracy and loss are in the [training history](../results/day6/training_history.csv). The [selected run](../results/day6/training.json) records the configuration and file fingerprints.

## Day 6 validation

The 36 validation photos come from just **two capture sessions**. One contains all nine apparently fresh examples and the other all 27 visibly spoiled examples. Session, camera setup and class therefore cannot be separated on this partition. An independent check that learned one cutoff using original pixel count on the training set alone got 35/36 right on validation. The classifier receives resized pixel data. The resolution result shows how informative the capture setup is, without establishing which visual cues the classifier used.

| Input or check | Photos scored | Correct | Macro F1 |
| --- | ---: | ---: | ---: |
| Original image, classifier alone | 36 | 36 | 1.000 |
| Brightness scaled to 65% / 135%, evaluated separately | 36 each | 36 each | 1.000 each |
| Original, restricted to detector successes | 27 | 27 | 1.000 |
| Gray masked crop, same accepted photos | 27 | 27 | 1.000 |
| Original framing, masked background replaced with solid blue, same accepted photos | 27 | 27 | 1.000 |
| Original pixel count alone | 36 | 35 | 0.964 |

Lighting and background changes are synthetic checks on the same images. We kept the original-photo input for integration because the paired crop gave the same predictions. The held-out 15 test photos were reserved for final evaluation. TR-6 is reserved for multiview demonstrations.

**Original-image confusion matrix.** Rows are the source labels and columns are classifier predictions.

| Actual | Apparently fresh | Visible spoilage |
| --- | ---: | ---: |
| Apparently fresh | 9 | 0 |
| Visible spoilage | 0 | 27 |

Zero of 27 visibly spoiled originals received an apparently-fresh prediction. The full pipeline returned a correct condition on 27/36 inputs (75%). It accepted 9/9 fresh and 18/27 spoiled photos. On the other nine spoiled inputs it returned eight `no_produce_detected` and one `multiple_objects`. These nine need to stay in the reported denominator. The sample sizes and capture setup limit claims about new bananas.

The [validation record](../results/day6/validation.json) gives confusion matrices, class recall, detection outcomes and warm inference timing. The [per-photo results](../results/day6/validation_predictions.csv) give the paths, original and crop scores, and stress-test decisions. On the RTX 4060 Laptop GPU, median classifier time was 37 ms per original (95th percentile 55 ms). This includes resizing, normalization, transfer and a completed prediction. File decoding and YOLO run outside that timer.

A separate run on this laptop using cached pretrained weights reproduced the trained parameters, every epoch's metrics and all validation outcomes. CPU and GPU agreed on all 36 original-image decisions. Their largest probability difference was below 0.000001. Both devices also returned the expected status for a fresh success, a spoiled success, a missed detection and a multiple-candidate detection. All 34 project tests and the installed dependency check passed.

## Examples to review

These files are under the downloaded Mendeley original images. On visual review, `FreshBanana (49).jpg` yielded a crop of the yellow fruit, and `RottenBanana (168).jpg` yielded a crop retaining the dark surface. YOLO missed the dark banana in `RottenBanana (166).jpg`. It reported multiple candidates in `RottenBanana (181).jpg`, although the photo shows one banana. Neither failure received a condition label. Before relying on these scores for new photos, evaluate independently identified bananas photographed across both conditions using comparable cameras and backgrounds, including dark specimens.

## Repeat the experiment

Run from the repository root. Start with the environment in the README. If the raw images or Day 3 PNGs are missing, run the first two commands before training. The first training run needs access to the public pretrained weights or their local cache.

```bash
python scripts/download_dataset.py mendeley_banana
python scripts/prepare_dataset.py
python scripts/train.py --device auto
python scripts/evaluate.py --device auto
python -m pytest -q
```

See the [Day 3 guide](day3.md) for full dataset setup including TR-6. Training writes the new best checkpoint locally and updates the training record. Evaluation loads it and scores validation only. Reruns on different machines can produce different timings or model files.
