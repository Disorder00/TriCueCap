"""Caption Memory Projection (A) and Frequency-Filtered Entity Prompt (B)."""

from collections import Counter

import nltk
import torch
from nltk.stem import WordNetLemmatizer
from torch.nn.functional import normalize


class CaptionBank:
    def __init__(self, captions, search_features, text_features):
        if search_features.shape != (len(captions), 1024) or text_features.shape != (len(captions), 512):
            raise ValueError('Expected aligned caption, RN50x64, and ViT-B/32 rows')
        self.captions = captions
        self.search = normalize(search_features.float(), dim=-1).to(search_features.dtype)
        self.support = normalize(self.search.float(), dim=-1)
        self.text = text_features

    def retrieve(self, image_queries, neighbors=9, temperature=.01):
        """Select projected caption memory and retrieve neighbors for entity counting."""
        query = normalize(image_queries.float(), dim=-1)
        distribution = (query @ self.support.T / temperature).softmax(dim=-1)
        projected = normalize(distribution @ self.support, dim=-1)
        memory_ids = (projected.to(self.search.dtype) @ self.search.T).topk(5).indices
        entity_ids = (query.to(self.search.dtype) @ self.search.T).topk(neighbors).indices
        return self.text[memory_ids].float(), entity_ids.tolist()


def entity_prompt(captions, minimum_frequency):
    lemma = WordNetLemmatizer()
    tags = nltk.pos_tag_sents([nltk.word_tokenize(caption) for caption in captions])
    counts = Counter(lemma.lemmatize(word.lower().strip()) for row in tags
                     for word, tag in row if tag in ('NN', 'NNS'))
    ranked = sorted(((count, word) for word, count in counts.items()), reverse=True)
    return [word for count, word in ranked if count >= minimum_frequency]


def prompt_text(entities):
    """Format the selected entities as the hard prompt for module B."""
    return 'There are ' + (', '.join(entities) if entities else 'something') + ' in image.'
