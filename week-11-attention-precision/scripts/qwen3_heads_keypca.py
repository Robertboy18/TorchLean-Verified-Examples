"""The naive variant, for comparison: key-only PCA and per-token quantization of queries and keys.

For every layer and key-value head we learn a basis of key directions from calibration text (PCA of the
post-RoPE keys). At evaluation we keep only the top r directions, so each score uses r features instead of
128, and we quantize those r query and key coordinates to `bits` bits (symmetric, per token and head, the
way integer attention kernels do). Values are untouched. We report perplexity on held-out WikiText-2.

Usage: experiment.py GPU BITS RANKS OUT.json   (BITS = 16 means bf16, no quantization)
"""
import json
import math
import sys
import time

import torch
from datasets import load_dataset
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

GPU, BITS, RANKS, OUT = int(sys.argv[1]), int(sys.argv[2]), [int(r) for r in sys.argv[3].split(",")], sys.argv[4]
DEV = f"cuda:{GPU}"
MODEL = "Qwen/Qwen3-8B"
L, N_CAL, N_EVAL = 1024, 16, 64

STATE = {"mode": "capture", "rank": 128, "bits": 16, "cov": {}, "basis": {}}


def quantize(x, bits):
    if bits >= 16:
        return x
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    return torch.round(x / scale).clamp(-qmax, qmax) * scale


def attn_fn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    # query: (b, nq, T, d), key/value: (b, nkv, T, d), post-RoPE
    li = module.layer_idx
    b, nq, T, d = query.shape
    nkv = key.shape[1]
    g = nq // nkv
    if STATE["mode"] in ("capture", "plain"):
        if STATE["mode"] == "capture":
            kf = key.float().transpose(0, 1).reshape(nkv, -1, d)
            c = torch.einsum("htd,hte->hde", kf, kf)
            STATE["cov"][li] = STATE["cov"].get(li, 0) + c
        qk, kk = query, key
    else:
        r = STATE["rank"]
        P = STATE["basis"][li][:, :, :r].to(query.dtype)          # (nkv, d, r)
        Pq = P.repeat_interleave(g, dim=0)                         # (nq, d, r)
        qk = torch.einsum("bhtd,hdr->bhtr", query, Pq)
        kk = torch.einsum("bhtd,hdr->bhtr", key, P)
        qk = quantize(qk.float(), STATE["bits"]).to(query.dtype)
        kk = quantize(kk.float(), STATE["bits"]).to(query.dtype)
    kk = kk.repeat_interleave(g, dim=1)
    vv = value.repeat_interleave(g, dim=1)
    s = torch.matmul(qk.float(), kk.float().transpose(-1, -2)) * (scaling if scaling is not None else d ** -0.5)
    causal = torch.ones(T, T, dtype=torch.bool, device=s.device).triu(1)
    s = s.masked_fill(causal, float("-inf"))
    p = torch.softmax(s, dim=-1).to(vv.dtype)
    out = torch.matmul(p, vv).transpose(1, 2).contiguous()
    return out, None


AttentionInterface.register("proj", attn_fn)


def windows(tok, split, n, offset):
    text = "\n\n".join(load_dataset("wikitext", "wikitext-2-raw-v1", split=split)["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    out = []
    for i in range(n):
        s = offset + i * L
        out.append(ids[s:s + L])
    return out


@torch.no_grad()
def ppl(model, seqs):
    nll, cnt = 0.0, 0
    for x in seqs:
        x = x.unsqueeze(0).to(DEV)
        loss = model(x, labels=x).loss
        nll += loss.item() * (x.shape[1] - 1)
        cnt += x.shape[1] - 1
    return math.exp(nll / cnt)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="proj").to(DEV).eval()
    cal = windows(tok, "train", N_CAL, 0)
    ev = windows(tok, "test", N_EVAL, 0)
    t0 = time.time()
    STATE["mode"] = "capture"
    with torch.no_grad():
        for x in cal:
            model(x.unsqueeze(0).to(DEV))
    for li, c in STATE["cov"].items():
        w, v = torch.linalg.eigh(c)                    # ascending
        STATE["basis"][li] = v.flip(-1).contiguous()  # columns: descending variance
    res = {"model": MODEL, "bits": BITS, "L": L, "n_cal": N_CAL, "n_eval": N_EVAL, "ppl": {}}
    STATE["mode"] = "plain"
    res["ppl_plain"] = ppl(model, ev)
    print(f"plain attention ppl={res['ppl_plain']:.4f}", flush=True)
    STATE["mode"] = "eval"
    STATE["bits"] = BITS
    for r in RANKS:
        STATE["rank"] = r
        res["ppl"][r] = ppl(model, ev)
        print(f"bits={BITS} rank={r} ppl={res['ppl'][r]:.4f} t={time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
