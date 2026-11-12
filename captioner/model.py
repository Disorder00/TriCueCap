"""Checkpoint-compatible visual prefix mapper and GPT-2 captioner."""

import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, 2 * width)
        self.fc2 = nn.Linear(2 * width, width)

    def forward(self, tokens):
        return self.fc2(self.fc1(tokens).relu())


class SelfAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.to_queries = nn.Linear(width, width, bias=False)
        self.to_keys_values = nn.Linear(width, 2 * width, bias=False)
        self.project = nn.Linear(width, width)

    def forward(self, tokens):
        batch, length, width = tokens.shape
        head_width = width // 8
        query = self.to_queries(tokens).reshape(batch, length, 8, head_width)
        key, value = self.to_keys_values(tokens).reshape(batch, length, 2, 8, head_width).unbind(2)
        weights = (torch.einsum('bnhd,bmhd->bnmh', query, key) * head_width ** -0.5).softmax(2)
        return self.project(torch.einsum('bnmh,bmhd->bnhd', weights, value).reshape_as(tokens))


class MapperBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = SelfAttention(width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = FeedForward(width)

    def forward(self, tokens):
        tokens = tokens + self.attn(self.norm1(tokens))
        return tokens + self.mlp(self.norm2(tokens))


class MapperStack(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(*(MapperBlock(width) for _ in range(8)))

    def forward(self, tokens):
        return self.layers(tokens)


class VisualMapper(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear = nn.Linear(512, 10 * width)
        self.prefix_const = nn.Parameter(torch.randn(10, width))
        self.transformer = MapperStack(width)

    def forward(self, images):
        image_tokens = self.linear(images).reshape(images.shape[0], 10, -1)
        prompt_tokens = self.prefix_const.expand(images.shape[0], -1, -1)
        return self.transformer(torch.cat((image_tokens, prompt_tokens), dim=1))[:, 10:]


class Captioner(nn.Module):
    def __init__(self):
        super().__init__()
        self.gpt = GPT2LMHeadModel(GPT2Config())
        self.mapping_network = VisualMapper(self.gpt.config.n_embd)
        self.memory_projection = nn.Linear(512, self.gpt.config.n_embd)

    @classmethod
    def from_checkpoint(cls, path, device):
        state = torch.load(path, map_location='cpu', weights_only=True)
        model = cls()
        weights = dict(state['model'])
        weights.update({f'memory_projection.{name}': value for name, value in state['projection'].items()})
        model.load_state_dict(weights, strict=True)
        return model.to(device).eval()

    def prefix(self, visual, memory, hard_tokens):
        """Join the visual prefix, projected memory (A), and entity prompt (B)."""
        hard = self.gpt.get_input_embeddings()(hard_tokens)
        return torch.cat((self.mapping_network(visual), self.memory_projection(memory), hard), dim=1)
