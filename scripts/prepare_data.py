import json
import shutil
from collections import defaultdict
from pathlib import Path
from PIL import Image

RAW_DIR = Path("wisard_raw/WISARDv1/train")
RAW_IMAGES = RAW_DIR / "images"
RAW_LABELS = RAW_DIR / "labels"

EVAL_IMAGES_DIR = Path("eval/images")
EVAL_JSONL_PATH = Path("eval/eval_v1.jsonl")
SPLIT_DIR = Path("data/wisard_split")

# Строгое разделение по вылетам (один вылет = только одна выборка)
EVAL_FLIGHT = "200717_Mission"
VAL_FLIGHTS = ["200528_Everson", "210417_MtErie"]
TRAIN_FLIGHTS = [
    "200402_Carnation",
    "200402_Karen",
    "200426_SkookumCreek",
    "200614_SuddenValley",
    "210327_Airfield",
]

# Лимит кадров на один полёт (оптимально для CPU; поставь None на GPU)
MAX_TRAIN_PER_FLIGHT = 60  # 5 вылетов * ~60 ≈ 280 кадров
MAX_VAL_PER_FLIGHT = 30    # 2 вылета * 30 = 60 кадров

def yolo_to_xyxy(yolo_line: str, img_w: int, img_h: int) -> list[int]:
    parts = yolo_line.strip().split()
    _, x_c, y_c, w, h = map(float, parts[:5])
    x1 = int((x_c - w / 2) * img_w)
    y1 = int((y_c - h / 2) * img_h)
    x2 = int((x_c + w / 2) * img_w)
    y2 = int((y_c + h / 2) * img_h)
    return [max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)]

def get_flight_id(filename: str) -> str:
    parts = filename.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else "unknown"

def sample_evenly(items: list, max_count: int | None) -> list:
    if not max_count or len(items) <= max_count:
        return items
    step = len(items) / max_count
    return [items[int(i * step)] for i in range(max_count)]

def copy_pair(img_path: Path, dst_img_dir: Path, dst_lbl_dir: Path):
    shutil.copy(img_path, dst_img_dir / img_path.name)
    src_lbl = RAW_LABELS / f"{img_path.stem}.txt"
    dst_lbl = dst_lbl_dir / f"{img_path.stem}.txt"
    if src_lbl.exists():
        shutil.copy(src_lbl, dst_lbl)
    else:
        dst_lbl.touch()

def main():
    all_images = sorted([
        p for p in list(RAW_IMAGES.glob("*.jpeg")) + list(RAW_IMAGES.glob("*.jpg"))
        if "_VIS_" in p.name
    ])
    if not all_images:
        raise FileNotFoundError(f"Не найдены VIS изображения в {RAW_IMAGES}")

    flights = defaultdict(list)
    for p in all_images:
        flights[get_flight_id(p.name)].append(p)

    # --- 1. СБОРКА EVAL НАБОРА (строго из EVAL_FLIGHT) ---
    if EVAL_IMAGES_DIR.exists():
        shutil.rmtree(EVAL_IMAGES_DIR)
    EVAL_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    eval_pool = sorted(flights[EVAL_FLIGHT])
    with_people = []
    empty_images = []

    for img_path in eval_pool:
        lbl_path = RAW_LABELS / f"{img_path.stem}.txt"
        lines = [l for l in lbl_path.read_text().splitlines() if l.strip()] if lbl_path.exists() else []
        if lines:
            areas = [float(l.split()[3]) * float(l.split()[4]) for l in lines]
            with_people.append((img_path, lines, min(areas)))
        else:
            empty_images.append(img_path)

    records = []
    used_stems = set()
    case_idx = 1

    # 8 обычных кадров с людьми (берём равномерно по ходу полёта)
    normal_selected = sample_evenly(with_people, 8)
    for img_path, lines, _ in normal_selected:
        dst_name = f"{case_idx:02d}.jpg"
        dst_path = EVAL_IMAGES_DIR / dst_name
        shutil.copy(img_path, dst_path)
        used_stems.add(img_path.stem)

        with Image.open(dst_path) as im:
            w, h = im.size
        records.append({
            "id": f"case_{case_idx:02d}",
            "image_path": f"eval/images/{dst_name}",
            "category": "normal",
            "expected_person": True,
            "boxes": [yolo_to_xyxy(line, w, h) for line in lines]
        })
        case_idx += 1

    # 2 пустых кадра без людей
    empty_selected = sample_evenly(empty_images, 2)
    for img_path in empty_selected:
        dst_name = f"{case_idx:02d}.jpg"
        dst_path = EVAL_IMAGES_DIR / dst_name
        shutil.copy(img_path, dst_path)
        used_stems.add(img_path.stem)

        records.append({
            "id": f"case_{case_idx:02d}",
            "image_path": f"eval/images/{dst_name}",
            "category": "edge_empty_forest",
            "expected_person": False,
            "boxes": []
        })
        case_idx += 1

    # 2 пограничных сложных кадра (с самыми мелкими людьми из оставшихся кадров полёта)
    remaining_people = [item for item in with_people if item[0].stem not in used_stems]
    hardest_people = sorted(remaining_people, key=lambda x: x[2])[:2]
    for img_path, lines, _ in hardest_people:
        dst_name = f"{case_idx:02d}.jpg"
        dst_path = EVAL_IMAGES_DIR / dst_name
        shutil.copy(img_path, dst_path)
        used_stems.add(img_path.stem)

        with Image.open(dst_path) as im:
            w, h = im.size
        records.append({
            "id": f"case_{case_idx:02d}",
            "image_path": f"eval/images/{dst_name}",
            "category": "edge_small_person",
            "expected_person": True,
            "boxes": [yolo_to_xyxy(line, w, h) for line in lines]
        })
        case_idx += 1

    # 2 невалидных файла для проверки API
    (EVAL_IMAGES_DIR / "invalid_text.jpg").write_text("not an image", encoding="utf-8")
    records.append({
        "id": f"case_{case_idx:02d}",
        "image_path": "eval/images/invalid_text.jpg",
        "category": "invalid",
        "expected_person": False,
        "boxes": []
    })
    case_idx += 1

    (EVAL_IMAGES_DIR / "invalid_empty.jpg").touch()
    records.append({
        "id": f"case_{case_idx:02d}",
        "image_path": "eval/images/invalid_empty.jpg",
        "category": "invalid",
        "expected_person": False,
        "boxes": []
    })

    with EVAL_JSONL_PATH.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # --- 2. СБОРКА TRAIN И VAL (строго из своих вылетов) ---
    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)

    train_images = []
    for fid in TRAIN_FLIGHTS:
        train_images.extend(sample_evenly(sorted(flights[fid]), MAX_TRAIN_PER_FLIGHT))

    val_images = []
    for fid in VAL_FLIGHTS:
        val_images.extend(sample_evenly(sorted(flights[fid]), MAX_VAL_PER_FLIGHT))

    for split_name, imgs in [("train", train_images), ("val", val_images)]:
        img_out = SPLIT_DIR / split_name / "images"
        lbl_out = SPLIT_DIR / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for p in imgs:
            copy_pair(p, img_out, lbl_out)

    yaml_content = f"""path: {SPLIT_DIR.resolve()}
train: train/images
val: val/images

names:
  0: person
"""
    (SPLIT_DIR / "data.yaml").write_text(yaml_content, encoding="utf-8")
    print(f"[OK] Eval:  {len(records)} кейсов (вылет: {EVAL_FLIGHT})")
    print(f"[OK] Val:   {len(val_images)} кадров (вылеты: {VAL_FLIGHTS})")
    print(f"[OK] Train: {len(train_images)} кадров (вылеты: {TRAIN_FLIGHTS})")

if __name__ == "__main__":
    main()
