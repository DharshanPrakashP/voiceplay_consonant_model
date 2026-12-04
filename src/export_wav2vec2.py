"""Export L2-ARCTIC Wav2Vec2 phoneme model (int8 quantized TorchScript) for SageMaker Serverless."""

from __future__ import annotations

import json
import os
import torch
from transformers import AutoModelForCTC, AutoProcessor

MODEL_ID = "mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme"


class Wav2Vec2CTCWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values).logits


def export(out_dir: str = "models") -> None:
    os.makedirs(out_dir, exist_ok=True)
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    mdl = AutoModelForCTC.from_pretrained(MODEL_ID).eval()

    # Dynamic int8 quantization on Linear layers (~315MB, ~100ms CPU)
    qmdl = torch.quantization.quantize_dynamic(mdl, {torch.nn.Linear}, dtype=torch.qint8)
    wrapper = Wav2Vec2CTCWrapper(qmdl).eval()

    dummy = torch.randn(1, 4800)
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, dummy)

    pt_path = os.path.join(out_dir, "w2v_phoneme_qint8.pt")
    vocab_path = os.path.join(out_dir, "w2v_vocab.json")
    traced.save(pt_path)
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(proc.tokenizer.get_vocab(), f, ensure_ascii=False, indent=2)

    print(f"Exported {pt_path} ({os.path.getsize(pt_path) / 1e6:.1f} MB) and {vocab_path}")


if __name__ == "__main__":
    export()
