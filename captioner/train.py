"""Train the visual prefix, memory projection, and GPT-2 from training captions."""

import argparse
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel

from .model import Captioner
from .retrieval import entity_prompt, prompt_text


def initialize(args):
    model = Captioner()
    if args.initial_captioner:
        weights = torch.load(args.initial_captioner, map_location='cpu', weights_only=True)
        expected = {name for name in model.state_dict() if not name.startswith('memory_projection.')}
        if weights.keys() != expected:
            raise ValueError('Expected a base captioner state dictionary')
        model.load_state_dict(weights, strict=False)
    else:
        model.gpt = GPT2LMHeadModel.from_pretrained(args.tokenizer)
        if model.gpt.config.n_embd != model.memory_projection.out_features:
            raise ValueError('Expected GPT-2 Base with 768 hidden channels')
    return model.to(args.device).train()


def training_batch(indices, tokens, entities, tokenizer, device):
    hard, text = [], []
    for i in indices.tolist():
        words = [word for word in entities[i][:10] if random.random() >= .4]
        hard.append(tokenizer.encode(prompt_text(list(dict.fromkeys(words)))))
        text.append(tokens[i])
    width = max(len(h) + len(t) for h, t in zip(hard, text))
    ids = torch.zeros((len(hard), width), dtype=torch.long, device=device)
    mask = torch.zeros((len(hard), width + 15), dtype=torch.long, device=device)
    labels = torch.full_like(mask, -100)
    for i, (h, t) in enumerate(zip(hard, text)):
        ids[i, :len(h) + len(t)] = torch.tensor(h + t, device=device)
        mask[i, :15 + len(h) + len(t)] = 1
        labels[i, 14 + len(h):14 + len(h) + len(t)] = torch.tensor(t, device=device)
    labels.masked_fill_((labels == tokenizer.eos_token_id) | (labels == 0), -100)
    return ids, mask, labels


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    data = torch.load(args.bank, map_location='cpu', weights_only=True)
    captions = data['captions']
    if len(set(captions)) < 6 or len(captions) < args.batch_size:
        raise ValueError('Need at least six distinct captions and one full batch')
    tokens = [tokenizer.encode(text) for text in captions]
    entities = data.get('entities')
    if entities is None:
        entities = [entity_prompt([text], 1) for text in captions]
    if len(entities) != len(captions):
        raise ValueError('Entity rows do not align with the training captions')
    search = F.normalize(data['search_features'].float().to(args.device), dim=-1).half()
    visual = data['text_features'].to(args.device)
    groups = {text: i for i, text in enumerate(captions)}
    group_ids = torch.tensor([groups[text] for text in captions], device=args.device)
    del data
    model = initialize(args)
    optimizer = torch.optim.AdamW([
        dict(params=(*model.gpt.parameters(), *model.mapping_network.parameters()), lr=2e-5),
        dict(params=model.memory_projection.parameters(), lr=1e-4),
    ], weight_decay=.01)
    batches = len(captions) // args.batch_size
    total = min(args.steps or batches * args.epochs, batches * args.epochs)
    rng = torch.Generator().manual_seed(args.seed)
    noise = torch.Generator(device=args.device).manual_seed(1030)
    use_amp = torch.device(args.device).type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    step = 0
    for epoch in range(args.epochs):
        order = torch.randperm(len(captions), generator=rng)[:batches * args.batch_size]
        for indices in order.split(args.batch_size):
            index = indices.to(args.device)
            ids, mask, labels = training_batch(indices, tokens, entities, tokenizer, args.device)
            with torch.no_grad():
                similarity = search[index] @ search.T
                similarity.masked_fill_(group_ids[index, None] == group_ids[None, :], -torch.inf)
                memory = visual[similarity.topk(5).indices].float()
                feature = F.normalize(visual[index].float(), dim=-1)
                feature = F.normalize(feature + torch.randn(feature.shape, device=args.device, generator=noise)
                                      * .016 ** .5, dim=-1)
            warmup = min((step + 1) / 100, 1.)
            decay = 1. if step < 100 else (total - step) / (total - 100)
            for group, rate in zip(optimizer.param_groups, (2e-5, 1e-4)):
                group['lr'] = rate * warmup * decay
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model.gpt(inputs_embeds=model.prefix(feature, memory, ids), attention_mask=mask).logits
                loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss at step {step + 1}')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            if step == 1 or step % 25 == 0 or step == total:
                print(f'Epoch {epoch + 1}, step {step}/{total}, loss {float(loss):.4f}', flush=True)
            if step == total:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                weights = {k: v for k, v in model.state_dict().items() if not k.startswith('memory_projection.')}
                torch.save(dict(model=weights, projection=model.memory_projection.state_dict()), args.output)
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--initial-captioner', type=Path)
    parser.add_argument('--tokenizer', default='gpt2', help='GPT-2 tokenizer and generic weights')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--batch-size', type=int, default=80)
    parser.add_argument('--seed', type=int, default=30)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.steps or 1) < 1:
        parser.error('Epochs, batch size and step limit must be positive')
    train(args)


if __name__ == '__main__':
    main()
