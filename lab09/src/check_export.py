"""Check that ONNX Runtime computes the same outputs as PyTorch (run after run_all)."""
import numpy as np
import onnxruntime
import torch

from bench_common import CHECKPOINT, IMAGES, ONNX_MODEL, RESULTS, build_model


def main():
    images = np.load(IMAGES)
    model = build_model()
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=False)["state_dict"])
    model.eval()
    with torch.inference_mode():
        reference = torch.cat([model(b) for b in torch.from_numpy(images).split(500)])
    session = onnxruntime.InferenceSession(str(ONNX_MODEL),
                                           providers=["CPUExecutionProvider"])
    output = session.run(None, {"image": images})[0]
    difference = float(np.abs(reference.numpy() - output).max())
    same = float((reference.numpy().argmax(1) == output.argmax(1)).mean())
    text = (f"images: {len(images)}\nlargest output difference: {difference:.2g}\n"
            f"same predicted class: {same:.2%}\n")
    (RESULTS / "export_check.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
