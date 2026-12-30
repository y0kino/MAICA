#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Layer-wise logit-lens readout (mechanism experiment 1).

For each layer L, project the final-position hidden state onto the A/B/C/D
vocabulary rows and take the argmax; report the layer where the answer first
appears and never changes afterwards ("settling layer").

Usage:
    python scripts/mech_logitlens.py --model Qwen/Qwen3-4B \
        --data data/cultsportqa.jsonl --limit 100 --out mech_logitlens.json

Requires tied input/output embeddings (Qwen/Llama/Gemma); otherwise pass
--lm_head to use model.get_output_embeddings().weight instead.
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

ARMS = ["A0", "A1", "A2", "A3", "A4", "A5", "A6"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--out", default="mech_logitlens.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map=a.device, trust_remote_code=True).eval()
    LID = [tok.encode(c, add_special_tokens=False)[0] for c in LET]
    W = model.get_output_embeddings().weight.detach().float()[LID]  # [4, d]
    norm = model.model.norm if hasattr(model.model, "norm") else None

    def lens(h):
        hn = h.float()
        if norm is not None:
            hn = norm(hn.unsqueeze(0)).squeeze(0)
        return (hn @ W.T).numpy()

    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")][:a.limit]
    agree = {arm: [] for arm in ARMS}
    settle = {arm: [] for arm in ARMS}
    for d in rows:
        opts = d["options"] if isinstance(d["options"], list) else json.loads(d["options"])
        en = d.get("en")
        if isinstance(en, str):
            en = json.loads(en)
        P, has_en = build(d["question"], opts, en)
        arms = ARMS if has_en else ["A0", "A5", "A6"]
        final = {}
        probs = {}
        for arm in arms:
            try:
                txt = tok.apply_chat_template([{"role": "user", "content": P[arm]}],
                                              tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
            except TypeError:
                txt = tok.apply_chat_template([{"role": "user", "content": P[arm]}],
                                              tokenize=False, add_generation_prompt=True)
            inp = tok(txt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                o = model(**inp)
            lp = torch.log_softmax(o.logits[0, -1].float()[LID], -1)
            ans = LET[int(lp.argmax())]
            if arm == "A5":
                ans = map_a5_answer(ans)
            final[arm] = ans
        if len(arms) != 7:
            continue
        for arm in ARMS:
            try:
                txt = tok.apply_chat_template([{"role": "user", "content": P[arm]}],
                                              tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False)
            except TypeError:
                txt = tok.apply_chat_template([{"role": "user", "content": P[arm]}],
                                              tokenize=False, add_generation_prompt=True)
            inp = tok(txt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                o = model(**inp, output_hidden_states=True)
            hs = o.hidden_states
            hs = hs[1:]  # drop embedding layer
            lab = []
            for h in hs:
                lg = lens(h[0, -1])
                am = int(np.argmax(lg))
                if arm == "A5":
                    am = 3 - am
                lab.append(LET[am])
            lab = np.array(lab)
            ans = final[arm]
            agree[arm].append((lab == ans).tolist())
            hits = np.where(lab == ans)[0]
            st = -1
            for li in hits:
                if np.all(lab[li:] == ans):
                    st = int(li)
                    break
            settle[arm].append(st)

    n = len(agree["A0"])
    out = {"n": n, "layers": len(agree["A0"][0]),
           "layer_agree": {arm: np.array(agree[arm]).mean(axis=0).tolist() for arm in ARMS},
           "settle_layer": {arm: {"mean": float(np.mean([x for x in settle[arm] if x >= 0]))
                                 if any(x >= 0 for x in settle[arm]) else None,
                                 "never_frac": float(np.mean([1 if x < 0 else 0 for x in settle[arm]])),
                                 "median": float(np.median([x for x in settle[arm] if x >= 0]))
                                 if any(x >= 0 for x in settle[arm]) else None}
                            for arm in ARMS}}
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    for arm in ARMS:
        s = out["settle_layer"][arm]
        print(arm, "settle mean", s["mean"], "median", s["median"], "never", s["never_frac"])


if __name__ == "__main__":
    main()
