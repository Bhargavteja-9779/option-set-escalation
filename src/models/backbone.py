"""Frozen text backbones used by every representation-based method.

Primary backbone: SmolLM2-135M-Instruct (Allal et al., 2025). The Q4_1 GGUF bundled in the PyPI
package `llm-smollm2==0.1.2` (sha256 b179c952...db53) is de-quantised to fp32 by
`transformers`. Using the SAME network for (a) open-ended generation, (b) likelihood scoring
and (c) the bounded parallel decision layer's features gives a matched comparison of decision
*formulations*.

Sentence features: mean-pooled hidden states of layer 15 (middle) and layer 30 (last),
concatenated -> 1152 dims. This choice was fixed before any experiment was run.

Secondary backbone (replication only): the 300-d static word vectors of spaCy en_core_web_md 3.7.1,
mean-pooled.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

from src.utils import CACHE, MODELS_CACHE

GGUF_FILE = "SmolLM2-135M-Instruct.Q4_1.gguf"
POOL_LAYERS = (15, 30)

_LM = {}


def load_lm():
    """Load (once) the SmolLM2 tokenizer + causal LM in fp32 eval mode on CPU."""
    if "m" not in _LM:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODELS_CACHE, gguf_file=GGUF_FILE)
        m = AutoModelForCausalLM.from_pretrained(MODELS_CACHE, gguf_file=GGUF_FILE, dtype=torch.float32)
        m.eval()
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        _LM["tok"], _LM["m"] = tok, m
    return _LM["tok"], _LM["m"]


def _key(texts, tag):
    h = hashlib.sha1(("\n".join(texts) + tag).encode()).hexdigest()[:16]
    return CACHE / f"feat_{tag}_{h}.npy"


def smollm_features(texts, batch_size: int = 64, use_cache: bool = True):
    """Return (n, 1152) float32 features. Results are cached on disk keyed by content hash."""
    import torch

    path = _key(texts, "smollm2_l15_l30")
    if use_cache and path.exists():
        return np.load(path)
    tok, m = load_lm()
    tok.padding_side = "right"
    order = np.argsort([len(t) for t in texts])  # length bucketing for speed
    out = np.zeros((len(texts), m.config.hidden_size * len(POOL_LAYERS)), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, len(texts), batch_size):
            idx = order[s : s + batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=64)
            hs = m.model(**enc, output_hidden_states=True).hidden_states
            mask = enc["attention_mask"].unsqueeze(-1).float()
            feats = [(hs[l] * mask).sum(1) / mask.sum(1) for l in POOL_LAYERS]
            out[idx] = torch.cat(feats, -1).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


_SPACY = {}


def spacy_features(texts, use_cache: bool = True):
    path = _key(texts, "spacy_md")
    if use_cache and path.exists():
        return np.load(path)
    import spacy

    if "nlp" not in _SPACY:
        _SPACY["nlp"] = spacy.load("en_core_web_md", disable=["parser", "ner", "tagger", "lemmatizer", "attribute_ruler"])
    nlp = _SPACY["nlp"]
    out = np.stack([d.vector for d in nlp.pipe(texts, batch_size=256)]).astype(np.float32)
    np.save(path, out)
    return out


def roberta_features(texts, use_cache: bool = True):
    """Mean-pooled last-layer states of RoBERTa-base (125M, bidirectional encoder), as bundled in spaCy
    en_core_web_trf 3.7.3 (GitHub release; MIT). Frozen; word pieces averaged per text."""
    path = _key(texts, "roberta_trf")
    if use_cache and path.exists():
        return np.load(path)
    import spacy

    if "trf" not in _SPACY:
        _SPACY["trf"] = spacy.load("en_core_web_trf", disable=["tagger", "parser", "attribute_ruler", "lemmatizer", "ner"])
    nlp = _SPACY["trf"]
    out = []
    for d in nlp.pipe(texts, batch_size=64):
        h = d._.trf_data.last_hidden_layer_state.dataXd
        out.append(np.asarray(h).mean(0))
    out = np.stack(out).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def featurize(texts, backbone: str = "smollm2"):
    if backbone == "smollm2":
        return smollm_features(texts)
    if backbone == "spacy_md":
        return spacy_features(texts)
    if backbone == "roberta":
        return roberta_features(texts)
    raise ValueError(backbone)


def time_featurize(texts, backbone="smollm2", batch_size=1, repeats=1):
    """Wall-clock per-text encoding latency without cache (used by the efficiency experiment)."""
    t = time.perf_counter()
    for _ in range(repeats):
        if backbone == "smollm2":
            smollm_features(texts, batch_size=batch_size, use_cache=False)
        else:
            spacy_features(texts, use_cache=False)
    return (time.perf_counter() - t) / (repeats * len(texts))
