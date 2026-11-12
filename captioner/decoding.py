"""Image–Text Guided Decoding (C) for GPT-2 beam search."""

import clip
import torch
from torch.nn.functional import normalize

BEAMS = 5
STRENGTH = 4.0


def next_logits(gpt, embedding):
    states = gpt.transformer(inputs_embeds=embedding, use_cache=False).last_hidden_state
    return gpt.lm_head(states[:, -1])


class ImageTextDecoder:
    def __init__(self, gpt, tokenizer, encoder):
        self.gpt = gpt
        self.tokenizer = tokenizer
        self.clip = encoder
        self.eos = [tokenizer.encode(period)[-1] for period in ('.', ' .')]

    def batch_alignment(self, tokens, lengths, images):
        batch, candidates, steps = tokens.shape
        strings = self.tokenizer.batch_decode([row[:int(length)].tolist()
                                                for row, length in zip(tokens.reshape(-1, steps).cpu(),
                                                                       lengths.flatten().cpu())])
        unique = list(dict.fromkeys(strings))
        positions = {text: i for i, text in enumerate(unique)}
        vectors = normalize(self.clip.encode_text(clip.tokenize(unique, truncate=True).to(tokens.device)).float(), dim=-1)
        indices = torch.tensor([positions[text] for text in strings], device=tokens.device)
        candidate_vectors = vectors[indices].reshape(batch, candidates, -1)
        return (candidate_vectors @ images.float().unsqueeze(-1)).squeeze(-1)

    @torch.no_grad()
    def captions(self, soft, image, candidate_count=BEAMS):
        batch, prefix_length, width = soft.shape
        device = soft.device
        histories = torch.empty((batch, 1, 0), dtype=torch.long, device=device)
        ended = torch.zeros((batch, 1), dtype=torch.bool, device=device)
        lengths = torch.zeros((batch, 1), device=device)
        cumulative = torch.zeros((batch, 1), device=device)
        row = torch.arange(batch, device=device)[:, None]
        for step in range(64):
            beam_count = histories.shape[1]
            prefix = soft[:, None].expand(-1, beam_count, -1, -1).reshape(-1, prefix_length, width)
            if step:
                text = self.gpt.transformer.wte(histories.reshape(batch*beam_count, step))
                prefix = torch.cat((prefix, text), dim=1)
            logits = next_logits(self.gpt, prefix).reshape(batch, beam_count, -1).softmax(-1).log()
            logits[ended] = -torch.inf
            logits[:, :, 0].masked_fill_(ended, 0)
            new_lengths = lengths + (~ended).float()
            scores = cumulative[:, :, None] + logits
            if step >= 2:
                proposal_scores, proposal_tokens = scores.topk(candidate_count, dim=-1)
                candidate_parents = torch.arange(beam_count, device=device).repeat_interleave(candidate_count)
                candidate_tokens = proposal_tokens.reshape(batch, -1)
                candidate_lengths = new_lengths[:, candidate_parents]
                candidates = torch.cat((histories[:, candidate_parents], candidate_tokens.unsqueeze(-1)), dim=-1)
                rank = proposal_scores.reshape(batch, -1) / candidate_lengths
                rank += STRENGTH * self.batch_alignment(candidates, candidate_lengths, image)
                top_rank, choice = rank.topk(BEAMS, dim=-1)
                parents, chosen_tokens = candidate_parents[choice], candidate_tokens[row, choice]
                cumulative = proposal_scores.reshape(batch, -1)[row, choice]
            else:
                rank = (scores / new_lengths[:, :, None]).reshape(batch, -1)
                top_rank, choice = rank.topk(BEAMS, dim=-1)
                parents, chosen_tokens = choice // logits.shape[-1], choice % logits.shape[-1]
                cumulative = top_rank * new_lengths[row, parents]
            histories = torch.cat((histories[row, parents], chosen_tokens.unsqueeze(-1)), dim=-1)
            lengths = new_lengths[row, parents]
            ended = ended[row, parents] | chosen_tokens.eq(self.eos[0]) | chosen_tokens.eq(self.eos[1])
            if ended.all():
                break
        return self.tokenizer.batch_decode([tokens[:int(length)].tolist()
                                            for tokens, length in zip(histories[:, 0].cpu(), lengths[:, 0].cpu())])
