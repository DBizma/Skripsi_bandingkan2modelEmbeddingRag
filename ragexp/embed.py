"""Pemanggilan model embedding (infrastruktur). Pooling dan normalisasi memakai ragexp.dense."""
import numpy as np

from .dense import l2_normalize, mean_pooling

INDOBERT = "LazarusNLP/all-indobert-base-v4"
OPENAI = "text-embedding-3-small"


class TransformerEmbedder:
    """Skenario B: IndoBERT via transformers, mean pooling (Persamaan 2.3) lalu normalisasi L2.

    max_length 128 mengikuti max_seq_length pada model card; teks yang lebih panjang dipotong.
    """

    def __init__(self, model_name=INDOBERT, max_length=128, batch_size=16, model=None, tokenizer=None):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model_name)
        self.model = (model or AutoModel.from_pretrained(model_name)).eval()
        self.max_length, self.batch_size = max_length, batch_size

    def encode(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(texts[i:i + self.batch_size], padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt")
            with self.torch.no_grad():
                h = self.model(**enc).last_hidden_state
            out.append(mean_pooling(h.numpy(), enc["attention_mask"].numpy()))
        return l2_normalize(np.vstack(out))


class OpenAIEmbedder:
    """Skenario A: OpenAI text-embedding-3-small. Butuh OPENAI_API_KEY di environment."""

    def __init__(self, model_name=OPENAI, batch_size=64):
        from openai import OpenAI
        self.client, self.model_name, self.batch_size = OpenAI(), model_name, batch_size

    def encode(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            resp = self.client.embeddings.create(model=self.model_name, input=texts[i:i + self.batch_size])
            out.extend(d.embedding for d in resp.data)
        return l2_normalize(np.array(out))
