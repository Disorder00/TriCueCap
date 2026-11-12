"""Build a training-caption bank and generate image captions."""

import argparse
import json
from pathlib import Path
from string import punctuation

import clip
import torch
from PIL import Image
from torch.nn.functional import normalize
from transformers import AutoTokenizer

from .decoding import ImageTextDecoder
from .model import Captioner
from .retrieval import CaptionBank, entity_prompt, prompt_text


def encode_text(encoder, captions, device):
    chunks = []
    for start in range(0, len(captions), 128):
        tokens = clip.tokenize(captions[start:start + 128], truncate=True).to(device)
        chunks.append(encoder.encode_text(tokens).cpu())
    return torch.cat(chunks)


@torch.inference_mode()
def build_bank(args):
    captions = json.loads(args.captions.read_text(encoding='utf-8'))
    if args.karpathy:
        splits = {'train', 'restval'} if args.include_restval else {'train'}
        captions = [sentence['raw'] for image in captions['images'] if image['split'] in splits
                    for sentence in image['sentences']]
    elif isinstance(captions, dict):
        captions = [caption for group in captions.values() for caption in group]
    if not isinstance(captions, list) or len(captions) < 9 or not all(
        isinstance(caption, str) and caption.strip() for caption in captions
    ):
        raise ValueError('Expected a JSON list with at least nine training captions')
    if args.normalize_captions:
        normalized = []
        for caption in captions:
            text = caption.strip()
            if text.isupper():
                text = text.lower()
            text = text[0].upper() + text[1:]
            normalized.append(text if text[-1] in punctuation else text + '.')
        captions = normalized
    search, _ = clip.load(args.search_encoder, device=args.device)
    visual, _ = clip.load(args.visual_encoder, device=args.device)
    torch.save({'captions': captions,
                'search_features': encode_text(search, captions, args.device),
                'text_features': encode_text(visual, captions, args.device)}, args.output)


@torch.inference_mode()
def caption_images(args):
    state = torch.load(args.bank, map_location=args.device, weights_only=True)
    bank = CaptionBank(**state)
    if not 5 <= args.neighbors <= len(bank.captions) or args.threshold < 1:
        raise ValueError('Check the retrieval count and frequency threshold')
    search, search_preprocess = clip.load(args.search_encoder, device=args.device)
    visual, visual_preprocess = clip.load(args.visual_encoder, device=args.device)
    model = Captioner.from_checkpoint(args.checkpoint, args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    decoder = ImageTextDecoder(model.gpt, tokenizer, visual)
    for path in args.images:
        with Image.open(path) as image:
            rgb = image.convert('RGB')
            query = search.encode_image(search_preprocess(rgb)[None].to(args.device))
            image_features = normalize(visual.encode_image(visual_preprocess(rgb)[None].to(args.device)).float(), dim=-1)
        memory, entity_ids = bank.retrieve(query, args.neighbors)
        entities = entity_prompt([bank.captions[i] for i in entity_ids[0]], args.threshold)
        hard = torch.tensor([tokenizer.encode(prompt_text(entities))], device=args.device)
        text = decoder.captions(model.prefix(image_features, memory, hard), image_features)[0]
        print(json.dumps({'image': str(path), 'caption': text, 'entities': entities}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(required=True)
    build = subcommands.add_parser('build-bank')
    build.add_argument('--captions', type=Path, required=True)
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--karpathy', action='store_true', help='Read the training split of a Karpathy annotation JSON')
    build.add_argument('--include-restval', action='store_true', help='Include COCO restval with --karpathy')
    build.add_argument('--normalize-captions', action='store_true')
    build.set_defaults(run=build_bank)
    caption = subcommands.add_parser('caption')
    caption.add_argument('--checkpoint', type=Path, required=True)
    caption.add_argument('--bank', type=Path, required=True)
    caption.add_argument('--tokenizer', default='gpt2')
    caption.add_argument('--neighbors', type=int, default=9)
    caption.add_argument('--threshold', type=int, default=5)
    caption.add_argument('images', nargs='+', type=Path)
    caption.set_defaults(run=caption_images)
    for command in (build, caption):
        command.add_argument('--device', default='cuda')
        command.add_argument('--search-encoder', default='RN50x64')
        command.add_argument('--visual-encoder', default='ViT-B/32')
    args = parser.parse_args()
    args.run(args)


if __name__ == '__main__':
    main()
