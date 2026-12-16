"""Export official OpenOCRv2 safetensors to the Lipla ONNX graph contract.

Export-only dependencies: torch 2.8, transformers 4.57, huggingface_hub < 1,
onnx, safetensors, pillow and numpy. Pass a local snapshot of the pinned
upstream model repository; executable modeling files are loaded from it.
"""

import argparse
import shutil
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel

UPSTREAM_REVISION = "e315659c76f611c02b1062e11cc95d4d71aab605"


class Detector(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        out = self.model(image)
        return (
            out.dense_logits,
            out.sparse_logits,
            out.sparse_coefficients,
            self.model.basis,
        )


class DecoderStep(nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, token_ids, memory, *past):
        position = torch._shape_as_tensor(past[0])[2].reshape(1)
        out = self.decoder.embedding(token_ids)
        present = []
        for i, layer in enumerate(self.decoder.decoder):
            cache = [past[2 * i], past[2 * i + 1]]
            out = layer.step(out, layer.cross_attn.project_kv(memory), cache, position)
            present.extend(cache)
        probabilities = self.decoder.tgt_word_prj(
            self.decoder.norm_out(out)[:, -1]
        ).softmax(-1)
        return probabilities, *present


def export(source, destination, mode, det_size):
    destination.mkdir(parents=True, exist_ok=True)

    def save(model, inputs, name, names, outputs, axes=None):
        torch.onnx.export(
            model.eval(),
            inputs,
            destination / f"openocrv2_{name}.onnx",
            input_names=names,
            output_names=outputs,
            dynamic_axes=axes,
            opset_version=18,
            dynamo=False,
        )

    subfolder = mode if mode == "det" else f"rec_{mode}"
    m = AutoModel.from_pretrained(
        str(source), subfolder=subfolder, trust_remote_code=True, local_files_only=True
    ).eval()
    with torch.no_grad():
        if mode == "det":
            spatial_axes = {2: "height", 3: "width"}
            map_axes = {2: "map_height", 3: "map_width"}
            save(
                Detector(m),
                (torch.zeros(1, 3, det_size, det_size),),
                "det_dynamic",
                ["pixel_values"],
                ["dense_logits", "sparse_logits", "sparse_coefficients", "basis"],
                {
                    "pixel_values": spatial_axes,
                    **dict.fromkeys(
                        ("dense_logits", "sparse_logits", "sparse_coefficients"),
                        map_axes,
                    ),
                },
            )
            return
        x = torch.zeros(1, 3, 32, 128)
        dyn = {"pixel_values": {0: "batch", 2: "height", 3: "width"}}
        if mode == "ctc":
            save(
                m,
                (x,),
                "rec_ctc",
                ["pixel_values"],
                ["probabilities"],
                {**dyn, "probabilities": {0: "batch", 1: "steps"}},
            )
        else:
            encoder, decoder = m.model.encoder, m.model.decoder
            memory = encoder(x)
            save(
                encoder,
                (x,),
                "rec_ar_encoder",
                ["pixel_values"],
                ["memory"],
                {**dyn, "memory": {0: "batch", 1: "positions"}},
            )
            caches = []
            names = ["token_ids", "memory"]
            outputs = ["probabilities"]
            axes = {
                "token_ids": {0: "batch"},
                "memory": {0: "batch", 1: "positions"},
                "probabilities": {0: "batch"},
            }
            for i, layer in enumerate(decoder.decoder):
                for kind in ("k", "v"):
                    caches.append(
                        torch.zeros(
                            1,
                            layer.self_attn.num_heads,
                            1,
                            layer.self_attn.head_dim,
                        )
                    )
                    p, q = f"past_{i}_{kind}", f"present_{i}_{kind}"
                    names.append(p)
                    outputs.append(q)
                    axes[p] = {0: "batch", 2: "past_steps"}
                    axes[q] = {0: "batch", 2: "present_steps"}
            save(
                DecoderStep(decoder),
                (torch.tensor([[decoder.bos]]), memory, *caches),
                "rec_ar_decoder",
                names,
                outputs,
                axes,
            )
    shutil.copyfile(
        source / subfolder / "characters.json",
        destination / f"openocrv2_{mode}_characters.json",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("mode", choices=["det", "ctc", "ar"])
    parser.add_argument("--det-size", type=int, default=384)
    args = parser.parse_args()
    if args.det_size < 32 or args.det_size % 32:
        parser.error("--det-size must be a positive multiple of 32")
    torch.set_num_threads(2)
    export(args.source, args.destination, args.mode, args.det_size)
