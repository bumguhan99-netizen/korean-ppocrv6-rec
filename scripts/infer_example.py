import math
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import paddle
import yaml


def load_recognizer(model_dir: str, use_gpu: bool = False):
    model_dir = Path(model_dir)
    yml = yaml.safe_load((model_dir / "inference.yml").read_text(encoding="utf-8"))
    chars = list(yml["PostProcess"]["character_dict"])
    if chars[-1] != " ":
        chars.append(" ")
    cfg = paddle.inference.Config(
        str(model_dir / "inference.json"),
        str(model_dir / "inference.pdiparams"),
    )
    if use_gpu:
        cfg.enable_use_gpu(512, 0)
    else:
        cfg.disable_gpu()
        cfg.set_cpu_math_library_num_threads(4)
    cfg.disable_glog_info()
    predictor = paddle.inference.create_predictor(cfg)
    inp = predictor.get_input_handle(predictor.get_input_names()[0])
    out = predictor.get_output_handle(predictor.get_output_names()[0])

    def recognize(img_bgr: np.ndarray, width_max: int = 3200) -> str:
        h, w = img_bgr.shape[:2]
        cw = min(width_max, max(1, math.ceil(48 * w / h)))
        ch = min(48, max(1, round(h * width_max / w)))
        resized = cv2.resize(img_bgr, (cw, ch))
        W = (max(320, cw) + 31) // 32 * 32
        x = np.zeros((1, 3, 48, W), np.float32)
        top = (48 - ch) // 2
        x[0, :, top : top + ch, :cw] = resized.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1.0
        inp.reshape(x.shape)
        inp.copy_from_cpu(x)
        predictor.run()
        ids = out.copy_to_cpu().argmax(axis=2)[0]
        valid = ids[(ids != 0) & np.r_[True, ids[1:] != ids[:-1]]]
        return unicodedata.normalize("NFC", "".join(chars[j - 1] for j in valid if 1 <= j <= len(chars)))

    return recognize


if __name__ == "__main__":
    import sys

    rec = load_recognizer(sys.argv[1], use_gpu=False)
    img = cv2.imread(sys.argv[2])
    print(rec(img))
