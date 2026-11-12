"""Generate predictions from prepared benchmark inputs and score them."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import clip
import torch
from torch.nn.functional import normalize
from transformers import AutoTokenizer

from .decoding import ImageTextDecoder
from .model import Captioner
from .retrieval import prompt_text


@torch.inference_mode()
def generate(bundle, checkpoint, encoder_path, tokenizer_path, device):
    data = torch.load(bundle, map_location='cpu', weights_only=True)
    rows = data['rows']
    visual, memory = data['visual'], data['memory']
    if visual.shape != (len(rows), 512) or memory.shape != (len(rows), 5, 512):
        raise ValueError('Prepared benchmark tensors do not align with the evaluation rows')
    model = Captioner.from_checkpoint(checkpoint, device)
    encoder, _ = clip.load(encoder_path, device=device)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    decoder = ImageTextDecoder(model.gpt, tokenizer, encoder.eval())
    hard_tokens = [tokenizer.encode(prompt_text(row['entities'])) for row in rows]
    buckets = defaultdict(list)
    for index, tokens in enumerate(hard_tokens):
        buckets[len(tokens)].append(index)
    predictions = [None] * len(rows)
    finished = 0
    for bucket in buckets.values():
        for start in range(0, len(bucket), 12):
            indices = bucket[start:start + 12]
            images = normalize(visual[indices].float().to(device), dim=-1)
            projected_memory = memory[indices].float().to(device)
            hard = torch.tensor([hard_tokens[i] for i in indices], device=device)
            captions = decoder.captions(model.prefix(images, projected_memory, hard), images)
            for i, caption in zip(indices, captions, strict=True):
                predictions[i] = dict(rows[i], prediction=caption)
            finished += len(indices)
            if finished // 250 != (finished - len(indices)) // 250 or finished == len(rows):
                print(f'Generated {finished}/{len(rows)} captions', flush=True)
    return predictions


def score(rows):
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.spice.spice import Spice
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    if not rows or len({row['image_name'] for row in rows}) != len(rows):
        raise ValueError('Expected nonempty predictions with unique evaluation IDs')
    tokenizer = PTBTokenizer()
    references = tokenizer.tokenize({row['image_name']: [{'caption': text} for text in row['captions']]
                                     for row in rows})
    predictions = tokenizer.tokenize({row['image_name']: [{'caption': row['prediction']}] for row in rows})
    metrics = {}
    for name, metric in (('BLEU4', Bleu(4)), ('METEOR', Meteor()), ('CIDEr', Cider()), ('SPICE', Spice())):
        value, _ = metric.compute_score(references, predictions)
        metrics[name] = 100 * float(value[3] if name == 'BLEU4' else value)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    inference = commands.add_parser('generate')
    inference.add_argument('--inputs', type=Path, required=True)
    inference.add_argument('--checkpoint', type=Path, required=True)
    inference.add_argument('--visual-encoder', default='ViT-B/32')
    inference.add_argument('--tokenizer', default='gpt2')
    inference.add_argument('--device', default='cuda')
    inference.add_argument('--output', type=Path, required=True)
    metrics = commands.add_parser('score')
    metrics.add_argument('--predictions', type=Path, required=True)
    metrics.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'generate':
        result = generate(args.inputs, args.checkpoint, args.visual_encoder, args.tokenizer, args.device)
    else:
        result = score(json.loads(args.predictions.read_text(encoding='utf-8')))
        print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
