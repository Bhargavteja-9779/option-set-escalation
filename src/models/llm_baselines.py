"""LLM baselines on the SAME backbone (SmolLM2-135M-Instruct):

  gen    : open-ended generation. The prompt lists the K options and allows 'none'; greedy
           decoding (max 16 new tokens); the output is mapped to an option by normalised
           string matching. Acceptance score = mean log-prob of the generated tokens.
  lik    : zero-shot Choice by option likelihood. log P(option text | prompt), length
           normalised; softmax over the K options.
  noulq  : zero-shot Noul by prompting. P('yes') / (P('yes') + P('no')) for
           "Does the message ask about '<option>'?", evaluated for all K options in one batch.

Each call records wall-clock latency, the number of prompt tokens, the number of generated
tokens and the number of forward passes.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from src.models.backbone import load_lm
from src.preprocessing.text import normalize

CHUNK = 32  # max sequences per forward pass (memory bound on an 8 GB machine)


def _chat_ids(tok, content):
    ids = tok.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                  return_tensors="pt")
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    return ids


def gen_prompt(text, options):
    opts = "\n".join(f"- {o}" for o in options)
    return (f"Choose the intent of the user message from the list of options. If none of the options applies, "
            f"answer: none.\nOptions:\n{opts}\nMessage: \"{text}\"\nAnswer with the option text only.")


def parse_generation(out: str, options):
    """Return option index, -2 for an explicit 'none' (escalate), -3 for unparseable."""
    o = normalize(out)
    norm_opts = [normalize(x) for x in options]
    hits = [(len(no), i) for i, no in enumerate(norm_opts) if no and (o == no or o.startswith(no) or f" {no} " in f" {o} ")]
    if hits:
        return max(hits)[1]
    if o.startswith("none") or o == "":
        return -2
    return -3


@torch.inference_mode()
def generate_decision(text, options, max_new_tokens=16):
    tok, m = load_lm()
    ids = _chat_ids(tok, gen_prompt(text, options))
    t0 = time.perf_counter()
    out = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=False,
                     output_scores=True, return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
    lat = time.perf_counter() - t0
    gen = out.sequences[0, ids.shape[1]:]
    lp = []
    for step, sc in enumerate(out.scores):
        lp.append(float(torch.log_softmax(sc[0], -1)[gen[step]]))
    txt = tok.decode(gen, skip_special_tokens=True)
    return {"pred_pos": parse_generation(txt, options), "text": txt, "conf": float(np.exp(np.mean(lp))) if lp else 0.0,
            "latency_s": lat, "prompt_tokens": int(ids.shape[1]), "gen_tokens": int(len(gen)),
            "forward_passes": int(len(gen))}


def _shared_prefix_hidden(m, prefix, suffixes, pad_id):
    """Run the prefix once, then all suffixes in parallel chunks on a copy of the prefix KV cache.
    Numerically equivalent (max abs diff ~1e-5, see tests) to running every prefix+suffix sequence.
    Returns (hidden state of the last prefix token, list of suffix hidden states, #forward passes)."""
    import copy

    o = m.model(input_ids=prefix[None], use_cache=True)
    pkv, h_last = o.past_key_values, o.last_hidden_state[0, -1]
    P = len(prefix)
    outs, passes = [], 1
    for c in range(0, len(suffixes), CHUNK):
        chunk = suffixes[c:c + CHUNK]
        B, Ls = len(chunk), max(len(x) for x in chunk)
        suf = torch.full((B, Ls), pad_id, dtype=torch.long)
        msk = torch.zeros((B, Ls), dtype=torch.long)
        for i, x in enumerate(chunk):
            suf[i, : len(x)] = torch.tensor(x)
            msk[i, : len(x)] = 1
        cache = copy.deepcopy(pkv)
        cache.batch_repeat_interleave(B)
        att = torch.cat([torch.ones((B, P), dtype=torch.long), msk], 1)
        h = m.model(input_ids=suf, attention_mask=att, past_key_values=cache).last_hidden_state
        outs += [h[i, : len(x)] for i, x in enumerate(chunk)]
        passes += 1
    return h_last, outs, passes


@torch.inference_mode()
def likelihood_decision(text, options):
    tok, m = load_lm()
    prefix = _chat_ids(tok, f"What is the intent of this message?\nMessage: \"{text}\"")[0]
    opt_ids = [tok(" " + o, add_special_tokens=False)["input_ids"] for o in options]
    t0 = time.perf_counter()
    h_last, hs, passes = _shared_prefix_hidden(m, prefix, opt_ids, tok.pad_token_id)
    scores = np.zeros(len(options), np.float32)
    for i, (oi, h) in enumerate(zip(opt_ids, hs)):
        # position t predicts token t+1: [last prefix token, option tokens[:-1]] predict option tokens
        hh = torch.cat([h_last[None], h[:-1]], 0)
        lp = torch.log_softmax(m.lm_head(hh), -1)  # vocabulary projection only where needed
        scores[i] = float(lp[torch.arange(len(oi)), torch.tensor(oi)].mean())
    lat = time.perf_counter() - t0
    return {"scores": scores, "latency_s": lat, "prompt_tokens": int(len(prefix)), "gen_tokens": 0,
            "forward_passes": passes, "tokens_processed": int(len(prefix) + sum(len(x) for x in opt_ids))}


NOUL_TEMPLATE = "Message: \"{text}\"\nDoes this message ask about '{opt}'? Answer yes or no."


@torch.inference_mode()
def noul_prompt_decision(text, options):
    tok, m = load_lm()
    marker = "\u0000OPT\u0000"
    full = tok.apply_chat_template([{"role": "user", "content": NOUL_TEMPLATE.format(text=text, opt=marker)}],
                                   add_generation_prompt=True, tokenize=False)
    pre_s, suf_s = full.split(marker)
    prefix = torch.tensor(tok(pre_s, add_special_tokens=False)["input_ids"])
    sufs = [tok(o + suf_s, add_special_tokens=False)["input_ids"] for o in options]
    yes = tok("yes", add_special_tokens=False)["input_ids"][0]
    Yes = tok("Yes", add_special_tokens=False)["input_ids"][0]
    no = tok("no", add_special_tokens=False)["input_ids"][0]
    No = tok("No", add_special_tokens=False)["input_ids"][0]
    t0 = time.perf_counter()
    _, hs, passes = _shared_prefix_hidden(m, prefix, sufs, tok.pad_token_id)
    last = m.lm_head(torch.stack([h[-1] for h in hs]))
    lat = time.perf_counter() - t0
    p = torch.softmax(last, -1)
    py, pn = p[:, yes] + p[:, Yes], p[:, no] + p[:, No]
    q = (py / (py + pn + 1e-12)).numpy()
    return {"q": q, "latency_s": lat, "prompt_tokens": int(len(prefix) + sum(len(x) for x in sufs)), "gen_tokens": 0,
            "forward_passes": passes}
