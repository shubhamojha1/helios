"""HF reference dump for Helios correctness checks. Test-only, never used by the server.

Usage: venv/Scripts/python tools/oracle.py "prompt" [--raw] [--out tools/oracle/out.json]

Runs in float32 so it matches the M3 f32 CPU reference. Writes:
  input_ids      prompt token ids (ChatML-templated unless --raw)
  step0_logits   full logits vector for the last prompt position
  greedy_ids     32 greedily generated token ids
  greedy_text    their decode
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = Path(__file__).resolve().parent.parent / "models" / "qwen2.5-0.5b-instruct"
N_GREEDY = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--raw", action="store_true", help="skip the chat template")
    ap.add_argument("--out", default="tools/oracle/out.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()

    if args.raw:
        text = args.prompt
    else:
        text = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}], tokenize=False, add_generation_prompt=True
        )
    enc = tok(text, return_tensors="pt")
    ids = enc.input_ids

    with torch.no_grad():
        logits = model(ids).logits[0, -1]
        out = model.generate(ids, attention_mask=enc.attention_mask, max_new_tokens=N_GREEDY, do_sample=False, top_p=None, top_k=None, temperature=None)
    greedy = out[0, ids.shape[1]:].tolist()

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "model": MODEL.name,
        "dtype": "float32",
        "prompt": args.prompt,
        "templated_text": text,
        "input_ids": ids[0].tolist(),
        "step0_logits": logits.tolist(),
        "step0_argmax": int(logits.argmax()),
        "greedy_ids": greedy,
        "greedy_text": tok.decode(greedy),
    }))
    print(f"wrote {path}: {ids.shape[1]} prompt tokens, greedy: {tok.decode(greedy)!r}")


if __name__ == "__main__":
    main()
