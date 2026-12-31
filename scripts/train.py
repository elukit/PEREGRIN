from pathlib import Path
import yaml
from PIL import Image
import ultralytics.data.dataset as dataset_mod
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
Image.init()
dataset_mod.NUM_THREADS = 1


def train():
    cfg_path = ROOT_DIR / "configs/default.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    t_cfg = cfg["training"]
    m_cfg = cfg["model"]

    base_weights = Path(m_cfg["base_weights"])
    if not base_weights.is_absolute():
        base_weights = ROOT_DIR / base_weights

    data_yaml = Path(t_cfg["data_yaml"])
    if not data_yaml.is_absolute():
        data_yaml = ROOT_DIR / data_yaml

    model = YOLO(str(base_weights))

    model.train(
        data=str(data_yaml),
        epochs=t_cfg["epochs"],
        imgsz=m_cfg["imgsz"],
        batch=t_cfg["batch"],
        optimizer=t_cfg.get("optimizer", "AdamW"),
        lr0=t_cfg.get("lr0", 0.001),
        lrf=t_cfg.get("lrf", 0.01),
        cos_lr=t_cfg.get("cos_lr", False),
        warmup_epochs=t_cfg.get("warmup_epochs", 2.0),
        scale=t_cfg.get("scale", 0.5),
        mosaic=t_cfg.get("mosaic", 1.0),
        close_mosaic=t_cfg.get("close_mosaic", 10),
        copy_paste=t_cfg.get("copy_paste", 0.0),
        erasing=t_cfg.get("erasing", 0.4),
        auto_augment=t_cfg.get("auto_augment", "randaugment"),
        seed=t_cfg.get("seed", 0),
        deterministic=t_cfg.get("deterministic", True),
        save_period=t_cfg.get("save_period", -1),
        device=m_cfg["device"],
        amp=t_cfg["amp"],
        workers=t_cfg["workers"],
        patience=t_cfg["patience"],
        project=str(ROOT_DIR / t_cfg["project"]),
        name=t_cfg["name"],
    )


if __name__ == "__main__":
    train()