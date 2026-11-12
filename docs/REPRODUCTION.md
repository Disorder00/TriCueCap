# Benchmark reproduction

The checkpoint records contain two state dictionaries named `model` and `projection`. The experiment archive preserves per-run protocols, metric outputs, and predictions where available. Its paths are experiment identifiers from the original environment.

## Data and checkpoints

| Evaluation | Checkpoint asset | Dataset and protocol |
|---|---|---|
| COCO Karpathy test | `tricuecap-coco.pt` | 5,000 images, COCO training-caption bank, EF 9 neighbors and frequency ≥ 5 |
| Flickr30k Karpathy test | `tricuecap-flickr30k-adapted.pt` | 1,000 images, COCO ViECap initialization followed by five Flickr30k caption-only epochs, EF 7 and 3 |
| Flickr30k → COCO | `tricuecap-flickr30k-only.pt` | Five epochs on Flickr30k captions from generic GPT-2 initialization. The source-only and TT runs use Flickr30k and COCO training captions respectively. |
| COCO → Flickr30k / NoCaps | `tricuecap-coco.pt` | Flickr30k Karpathy test or NoCaps validation. See the corresponding protocol for the retrieval corpus and EF configuration. |
| MSVD test | `tricuecap-msvd.pt` | 670 videos with five sampled frames per video, EF 7 and 5 |
| MSR-VTT test | `tricuecap-msrvtt.pt` | 2,990 videos with five sampled frames per video, EF 7 and 6 |

The image experiments use the [Karpathy caption splits](https://cs.stanford.edu/people/karpathy/deepimagesent/). [MS COCO](https://cocodataset.org/#download) supplies the image files. The [IFCap v1.0 release](https://github.com/boreng0817/IFCap/releases/tag/v1.0) supplies the COCO EF frequency cache, NoCaps evaluation metadata, and the sampled frames and caption splits used for the video experiments. [NoCaps](https://nocaps.org/download) documents the validation data.

## COCO main result

The exact-input evaluation uses `tricuecap-coco-eval-inputs.pt`, which stores ordered test IDs, reference captions, visual features, A memory features, and the entity prompts used in the experiment. Run generation and scoring separately. The metric evaluator requires Java for METEOR, SPICE, and PTB tokenization.

```bash
python -m pip install -r requirements-eval.txt
python -m captioner.evaluate generate --inputs tricuecap-coco-eval-inputs.pt --checkpoint tricuecap-coco.pt --output predictions/coco.json
python -m captioner.evaluate score --predictions predictions/coco.json --output predictions/coco_metrics.json
```

Expected COCO scores are BLEU-4 **31.00**, METEOR **26.90**, CIDEr **109.31**, and SPICE **20.87**. The score command also accepts any archived `predictions.json` with `image_name`, `captions`, and `prediction` fields. For other datasets, the experiment archive provides recorded predictions and configurations for rescoring. The prepared generation bundle currently covers the COCO main result.

## Caption-only training

Build a bank from the training split only, then train the visual mapper, memory projection, and GPT-2. The bank may include an `entities` list aligned with the training captions to supply preprocessed nouns. The training command accepts an optional base captioner checkpoint for experiments initialized from ViECap.

```bash
python -m captioner build-bank --captions dataset_flickr30k.json --karpathy --normalize-captions --output flickr30k_bank.pt
python -m captioner.train --bank flickr30k_bank.pt --epochs 5 --batch-size 80 --seed 30 --output flickr30k_checkpoint.pt
```

Use `--initial-captioner` to supply a ViECap base checkpoint and `--steps 1000` for a 1,000-step run. The portable trainer implements the same model inputs and objectives. The archived runs used dataset-specific cached noun lists, padding, and sampling code, so this trainer should be used as a training entry point, with exact reported scores reproduced from the archived checkpoints and inputs.

## Release assets

The release asset set consists of the five checkpoints above, `tricuecap-coco-eval-inputs.pt`, `tricuecap-experiment-records.tar.gz`, and `SHA256SUMS`. Use the checksums to verify each downloaded file before evaluation.
