#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Layer-wise activation patching (mechanism experiment 2, causal evidence).

For every question where an arm flips the answer relative to A0, replace the
decoder layer output at the decision position with:
  solo   : the A0 arm's value at the same layer/position
  random : a random vector with the same norm
  silent : the A6 (neutral lead-in) arm's value at the same layer/position
and measure how often the answer returns to A0's answer.

Usage:
    python scripts/mech_patch.py --model Qwen/Qwen3-4B \
        --data data/cultsportqa.jsonl --limit 150 --arms A1,A5 --stride 1 \
        --out patch.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from maica.arms import LET, build, map_a5_answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--arms", default="A1,A5")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default="patch.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map=a.device, trust_remote_code=True).eval()
    LID = [tok.encode(c, add_special_tokens=False)[0] for c in LET]
    cfg = model.config
    nL = getattr(cfg, "num_hidden_layers", None)
    if nL is None and hasattr(cfg, "text_config"):
        nL = cfg.text_config.num_hidden_layers
    stack = model.model
    if not hasattr(stack, "layers"):
        stack = stack.language_model
    layers = list(range(0, nL, a.stride))

    st = {"ref": None, "layer": None, "mode": "solo", "li": -1}

    def hook_factory(i):
        def hook(module, args, output):
            if st["ref"] is None or st["layer"] != i:
                return None
            h = output[0] if isinstance(output, tuple) else output
            h = h.clone()
            v = st["ref"].to(h.dtype)
            if st["mode"] == "random":
                r = torch.randn_like(v)
                r = r / r.norm().clamp_min(1e-6) * v.norm().clamp_min(1e-6)
                h[0, -1] = r
            else:
                h[0, -1] = v
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
        return hook

    for i in range(nL):
        stack.layers[i].register_forward_hook(hook_factory(i))

    def run(text, ref=None, layer=None, mode="solo", capture=False):
        st["ref"] = ref
        st["layer"] = layer
        st["mode"] = mode
        try:
            txt = tok.apply_chat_template([{"role": "user", "content": text}],
                                          tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
        except TypeError:
            txt = tok.apply_chat_template([{"role": "user", "content": text}],
                                          tokenize=False, add_generation_prompt=True)
        inp = tok(txt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            o = model(**inp, output_hidden_states=capture)
        lp = torch.log_softmax(o.logits[0, -1].float()[LID], -1)
        ans = LET[int(lp.argmax())]
        hs = [h[0, -1].detach().clone() for h in o.hidden_states] if capture else None
        return ans, hs

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")][:a.limit]
    arms = a.arms.split(",")
    res = {"model": a.model, "n_items": len(rows), "arms": arms, "layers": layers,
           "n_flip": {arm: 0 for arm in arms}, "results": {}}
    for arm in arms:
        res["results"][arm] = {"solo": [0] * len(layers), "random": [0] * len(layers),
                               "silent": [0] * len(layers), "n": 0}
    for d in rows:
        opts = d["options"] if isinstance(d["options"], list) else json.loads(d["options"])
        en = d.get("en")
        if isinstance(en, str):
            en = json.loads(en)
        P, has_en = build(d["question"], opts, en)
        if not has_en:
            continue
        base_ans, ref_hs = run(P["A0"], capture=True)
        a6_ans, a6_hs = run(P["A6"], capture=True)
        for arm in arms:
            ans_arm, hs_arm = run(P[arm], capture=True)
            aa_orig = map_a5_answer(ans_arm) if arm == "A5" else ans_arm
            if aa_orig == base_ans:
                continue
            res["n_flip"][arm] += 1
            for li in layers:
                hi = li + 1
                base_ord = map_a5_answer(base_ans) if arm == "A5" else base_ans
                r1, _ = run(P[arm], ref=ref_hs[hi], layer=li, mode="solo")
                r2, _ = run(P[arm], ref=ref_hs[hi], layer=li, mode="random")
                r3, _ = run(P[arm], ref=a6_hs[hi], layer=li, mode="silent")
                if arm == "A5":
                    r1, r2, r3 = map_a5_answer(r1), map_a5_answer(r2), map_a5_answer(r3)
                res["results"][arm]["solo"][layers.index(li)] += int(r1 == base_ord)
                res["results"][arm]["random"][layers.index(li)] += int(r2 == base_ord)
                res["results"][arm]["silent"][layers.index(li)] += int(r3 == base_ord)
                res["results"][arm]["n"] += 1
    for arm in arms:
        c = res["results"][arm]
        n = max(c["n"], 1)
        for k in ("solo", "random", "silent"):
            c[k] = [x / n for x in c[k]]
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    for arm in arms:
        c = res["results"][arm]
        print("==", arm, "n_flip", res["n_flip"][arm], "==")
        for i, li in enumerate(layers):
            print("%4d solo %.3f random %.3f silent %.3f" % (li, c["solo"][i], c["random"][i], c["silent"][i]))


if __name__ == "__main__":
    main()
