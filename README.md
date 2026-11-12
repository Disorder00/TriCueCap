# TriCueCap

TriCueCap combines a CLIP-to-GPT-2 visual prefix, five projected caption-memory tokens, a frequency-filtered entity prompt, and image–text scoring during beam search.

| File | Role |
|---|---|
| `captioner/model.py` | Visual prefix mapper, GPT-2, and memory projection |
| `captioner/retrieval.py` | Caption-bank projection and entity frequency filtering |
| `captioner/decoding.py` | CLIP-guided beam search |
| `captioner/__main__.py` | Caption-bank construction and image captioning |
| `captioner/train.py` | Caption-only training for the complete architecture |
| `captioner/evaluate.py` | Batch generation from prepared benchmark inputs and COCO-format metrics |

## Setup

The implementation was tested with Python 3.10, PyTorch 2.4.0, and CUDA 11.8. Install PyTorch for your hardware before installing the remaining dependencies.

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader punkt_tab averaged_perceptron_tagger_eng wordnet
```

## Run inference

Supply an experiment checkpoint with the `model` and `projection` state dictionaries and a UTF-8 JSON list of training captions. Keep the caption order when rebuilding a bank for a benchmark. The checkpoint is a separate asset and must be supplied before running inference.

```bash
python -m captioner build-bank --captions train_captions.json --output bank.pt
python -m captioner caption --checkpoint checkpoint.pt --bank bank.pt image.jpg
```

Each output line is a JSON object containing the image path, the generated caption, and the retained prompt entities. The defaults use nine neighbors and a frequency threshold of five for COCO. To use the Flickr30k configuration, pass `--neighbors 7 --threshold 3`. Use `--search-encoder`, `--visual-encoder`, and `--tokenizer` to supply local assets for an offline run.

The benchmark runs used cached image and caption features. The COCO main result used IFCap's released entity counts. The command above recomputes retrieval and entity counts from images and training captions, so exact benchmark reproduction requires the archived evaluation inputs and the original checkpoint.

See [benchmark reproduction](docs/REPRODUCTION.md) for dataset sources, checkpoint names, training commands, evaluation commands, and the expected scores.

## Method references

- The visual mapper is a checkpoint-compatible implementation of the visual-prefix architecture used in [ViECap](https://github.com/FeiElysia/ViECap).
- Caption-bank projection adapts the support-memory projection in [DeCap](https://github.com/dhg-wei/DeCap).
- The entity prompt uses the frequency rule described in [IFCap](https://aclanthology.org/2024.emnlp-main.1153/).
- Image–text scoring during decoding is inspired by ITs in [MeaCap](https://openaccess.thecvf.com/content/CVPR2024/html/Zeng_MeaCap_Memory-Augmented_Zero-shot_Image_Captioning_CVPR_2024_paper.html).
- CLIP is installed as an external dependency from [OpenAI CLIP](https://github.com/openai/CLIP).
