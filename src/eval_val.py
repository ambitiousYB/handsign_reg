"""
Chọn ngưỡng tin cậy `--conf` trên TẬP VALIDATION, không đụng tới tập test.

Đường cong trong `evaluate.py` tính trên tập test. Chọn ngưỡng trên chính tập dùng
để báo cáo kết quả là một dạng rò rỉ nhẹ. Script này dựng lại đúng tập val của lần
huấn luyện (theo cấu hình lưu trong best.pt), chạy checkpoint trên đó và xuất
đường cong độ phủ / độ chính xác theo ngưỡng.

    python src/eval_val.py --run runs/transformer_provided --manifest <đường dẫn manifest.csv>

Sinh ra trong thư mục run:
  - val_preds.npz              y, pred, prob trên tập val
  - confidence_curve_val.csv   đường cong để chọn --conf

Lưu ý: đường cong chỉ xét ngưỡng tin cậy (p top-1). Khi chạy streaming, stream.py
còn lọc thêm theo margin và số cửa sổ đồng thuận, nên tỉ lệ được trả lời thực tế
sẽ thấp hơn một chút.

Cần dữ liệu landmark (các file .npz mà manifest trỏ tới), nên chạy trên Kaggle.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURE_DIM, StreamConfig, TrainConfig  # noqa: E402
from dataset import SignDataset, build_label_map  # noqa: E402
from evaluate import confidence_curve  # noqa: E402
from models import build_model  # noqa: E402
from splits import make_splits  # noqa: E402
from train import evaluate, load_manifest  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="thư mục chứa best.pt")
    ap.add_argument("--manifest", default="",
                    help="đường dẫn manifest.csv; bỏ trống = dùng đường dẫn lưu trong "
                         "checkpoint (chỉ đúng nếu vẫn là phiên Kaggle cũ)")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    run = Path(args.run)
    st = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    tcfg = st["cfg"]                                   # vars(args) của train.py
    manifest = args.manifest or tcfg["manifest"]
    print(f"[i] Checkpoint: {run / 'best.pt'}  (epoch {st.get('epoch')}, {st.get('arch')})")
    print(f"[i] Manifest  : {manifest}")
    print(f"[i] Dựng lại phép chia '{tcfg['split_mode']}', seed {tcfg['seed']}")

    df = load_manifest(manifest, tcfg["min_per_class"], tcfg["top_k_classes"])
    splits = make_splits(df, mode=tcfg["split_mode"], seed=tcfg["seed"])

    # Bộ nhãn dựng lại phải trùng khít với checkpoint; nếu không thì manifest đã
    # khác lúc huấn luyện và tập val dựng lại không còn đáng tin.
    label_to_idx = build_label_map(df, with_nosign=tcfg.get("nosign_ratio", 0) > 0)
    if label_to_idx != st["label_to_idx"]:
        a, b = set(label_to_idx), set(st["label_to_idx"])
        sys.exit(f"[x] Bộ nhãn không khớp checkpoint: thừa {sorted(a - b)[:5]}, "
                 f"thiếu {sorted(b - a)[:5]}. Kiểm tra lại --manifest.")
    n_classes = len(label_to_idx)
    print(f"[i] Tập val: {len(splits['val'])} clip, {n_classes} lớp (khớp checkpoint)")

    cfg = TrainConfig(model=st["arch"], hidden=st["hidden"], layers=st["layers"],
                      dropout=st["dropout"], seed=tcfg["seed"])
    ds = SignDataset(df, splits["val"], label_to_idx, cfg, train=False, cache=False)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                    num_workers=args.workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(st["arch"], st.get("feature_dim", FEATURE_DIM), n_classes,
                        st["hidden"], st["layers"], 0.0).to(device)
    model.load_state_dict(st["model"])

    m, y, pred, prob = evaluate(model, dl, device, n_classes)
    print(f"[i] VAL  acc {m['acc']:.4f}  macro-F1 {m['macro_f1']:.4f}  top5 {m['top5']:.4f}")

    np.savez(run / "val_preds.npz", y=y, pred=pred, prob=prob)
    (run / "val_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    df_cv = confidence_curve(y, pred, prob, run, name="confidence_curve_val.csv")

    print("\nĐỘ CHÍNH XÁC THEO NGƯỠNG TIN CẬY (tập val):")
    print(df_cv.to_string(index=False))
    cur = StreamConfig().conf_threshold
    row = df_cv[np.isclose(df_cv["nguong"], cur)]
    if len(row):
        r = row.iloc[0]
        print(f"\nNgưỡng hiện dùng {cur:.2f}: trả lời {r['do_phu']:.1%} số clip val, "
              f"đúng {r['do_chinh_xac']:.1%} trên số đó.")
    print(f"\nĐã lưu val_preds.npz, val_metrics.json, confidence_curve_val.csv vào {run}/")


if __name__ == "__main__":
    main()
