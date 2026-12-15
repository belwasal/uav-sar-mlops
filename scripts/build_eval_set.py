import argparse
import json
import shutil
from pathlib import Path


def parse_yolo_txt(txt_path: Path) -> list[dict]:
    boxes = []
    if not txt_path.exists():
        return boxes
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            cls_id = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
            boxes.append({
                "class_id": cls_id,
                "bbox_norm": [xc, yc, w, h],
                "area_norm": round(w * h, 6),
            })
    return boxes


def main():
    parser = argparse.ArgumentParser(description="Сборка eval_v1 из WiSARD RGB")
    parser.add_argument("--src", type=Path, required=True, help="Путь к папке VIS_0003")
    parser.add_argument("--out", type=Path, default=Path("eval"), help="Выходная папка eval")
    args = parser.parse_args()

    img_out = args.out / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    images = sorted(
        list(args.src.glob("*.jpeg")) + list(args.src.glob("*.jpg")) + list(args.src.glob("*.png"))
    )
    if not images:
        raise FileNotFoundError(f"В папке {args.src} не найдены изображения")

    with_person = []
    empty_frames = []

    for img_path in images:
        boxes = parse_yolo_txt(img_path.with_suffix(".txt"))
        if boxes:
            min_area = min(b["area_norm"] for b in boxes)
            with_person.append((min_area, img_path, boxes))
        else:
            empty_frames.append((0.0, img_path, []))

    # Сортируем кадры с людьми по размеру объекта: от самых мелких к крупным
    with_person.sort(key=lambda x: x[0])

    # Отбираем: 5 мелких (пограничные), 8 обычных (крупнее), до 5 пустых (фон)
    edge_small = with_person[:5]
    normal = with_person[-8:] if len(with_person) >= 13 else with_person[5:]
    edge_empty = empty_frames[:5]

    records = []
    idx = 1

    def add_case(img_path: Path, boxes: list[dict], category: str, expected_has_person: bool):
        nonlocal idx
        dst = img_out / img_path.name
        shutil.copy2(img_path, dst)
        records.append({
            "id": f"eval_{idx:03d}",
            "image_path": str(dst.as_posix()),
            "category": category,
            "expected_has_person": expected_has_person,
            "expected_route": "priority_review" if expected_has_person else "safe_reject",
            "gt_boxes": [b["bbox_norm"] for b in boxes],
            "source_flight": args.src.name,
        })
        idx += 1

    for _, p, b in normal:
        add_case(p, b, "normal_person", True)
    for _, p, b in edge_small:
        add_case(p, b, "edge_small_person", True)
    for _, p, b in edge_empty:
        add_case(p, b, "edge_empty", False)

    # 2 искусственных невалидных случая для проверки обработки ошибок API
    empty_file = img_out / "invalid_empty.jpg"
    empty_file.write_bytes(b"")
    records.append({
        "id": f"eval_{idx:03d}",
        "image_path": str(empty_file.as_posix()),
        "category": "invalid",
        "expected_has_person": None,
        "expected_route": "error",
        "gt_boxes": [],
        "source_flight": "synthetic_invalid",
    })
    idx += 1

    corrupt_file = img_out / "invalid_corrupt.jpg"
    corrupt_file.write_text("not an image content", encoding="utf-8")
    records.append({
        "id": f"eval_{idx:03d}",
        "image_path": str(corrupt_file.as_posix()),
        "category": "invalid",
        "expected_has_person": None,
        "expected_route": "error",
        "gt_boxes": [],
        "source_flight": "synthetic_invalid",
    })

    jsonl_path = args.out / "eval_v1.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Готово: {len(records)} кейсов -> {jsonl_path}")
    print(f"  normal_person: {len(normal)}")
    print(f"  edge_small_person: {len(edge_small)}")
    print(f"  edge_empty: {len(edge_empty)}")
    print(f"  invalid: 2")


if __name__ == "__main__":
    main()
