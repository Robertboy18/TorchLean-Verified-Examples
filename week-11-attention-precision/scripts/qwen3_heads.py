"""How many features per attention head does Qwen3-8B need at a given precision?

From calibration text (16 windows of WikiText-2 train) we learn, for every layer and key-value head, the
best rank-r approximation of the score q.k under the empirical query and key covariances. With SHARE=1 the
query covariance is pooled over each group of query heads, so the key features are shared exactly as in
grouped-query attention. At evaluation each score uses r features instead of 128. Query features are
quantized per token and key features per channel (symmetric, to `bits` bits). Values are untouched. We
report perplexity on 64 windows of 1024 tokens of WikiText-2 test.

Usage: SHARE=1 python3 qwen3_heads.py 0 BITS RANKS OUT.json   (BITS = 16 means bf16, no quantization;
       set CUDA_VISIBLE_DEVICES to pick the GPU)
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
import os
SHARE = os.environ.get("SHARE", "0") == "1"   # one key basis per key-value head (GQA-compatible KV cache)

STATE = {"mode": "capture", "rank": 128, "bits": 16, "cov": {}, "covq": {}, "basis": {}, "Uq": {}, "Vk": {}}


def quantize(x, bits):
    if bits >= 16:
        return x
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
    return torch.round(x / scale).clamp(-qmax, qmax) * scale


def quantize_channel(x, bits):
    if bits >= 16:
        return x
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().amax(dim=-2, keepdim=True).clamp_min(1e-8) / qmax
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
            qf = query.float().transpose(0, 1).reshape(nq, -1, d)
            cq = torch.einsum("htd,hte->hde", qf, qf)
            STATE["covq"][li] = STATE["covq"].get(li, 0) + cq
        qk, kk = query, key
    else:
        r = STATE["rank"]
        Uq = STATE["Uq"][li][:, :, :r]                              # (nq, d, r) query features
        Vk = STATE["Vk"][li][:, :, :r]                              # (nq, d, r) key features, one set per query head
        qk = torch.einsum("bhtd,hdr->bhtr", query.float(), Uq)
        kk = torch.einsum("bhtd,hdr->bhtr", key.float().repeat_interleave(g, dim=1), Vk)
        qk = quantize(qk, STATE["bits"])                             # per token
        kk = quantize_channel(kk, STATE["bits"])                     # per channel over tokens (KIVI-style)
        kk = kk.to(query.dtype); qk = qk.to(query.dtype)
    if STATE["mode"] in ("capture", "plain"):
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
    def msqrt(c, inv):
        w, v = torch.linalg.eigh(c.double())
        w = w.clamp_min(w.max() * 1e-7)
        p = -0.5 if inv else 0.5
        return (v * w ** p) @ v.T
    for li, ck in STATE["cov"].items():
        cq = STATE["covq"][li]; nq, nkv = cq.shape[0], ck.shape[0]; g = nq // nkv
        Us, Vs = [], []
        for h in range(nq):
            Sk = ck[h // g]
            Sq = cq[(h // g) * g:(h // g + 1) * g].mean(0) if SHARE else cq[h]
            Aq, Ak = msqrt(Sq, False), msqrt(Sk, False)
            U, S, Vt = torch.linalg.svd(Aq @ Ak)
            Uq = msqrt(Sq, True) @ U * S.sqrt()           # q features: Uq^T q
            Vk = msqrt(Sk, True) @ Vt.T * S.sqrt()        # k features: Vk^T k, so q^T Uq Vk^T k
            Us.append(Uq.float()); Vs.append(Vk.float())
        STATE["Uq"][li] = torch.stack(Us).to(DEV); STATE["Vk"][li] = torch.stack(Vs).to(DEV)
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
