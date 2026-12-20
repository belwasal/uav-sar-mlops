from collections import defaultdict
from pipeline.metrics import compute_iou


def compute_tide_errors(
    predictions: list[dict],
    ground_truths: dict[str, list[list[float]]],
    conf_thresh: float = 0.25,
    fg_iou: float = 0.5,
    bg_iou: float = 0.1,
) -> dict:
    """
    6.1. Статистическая декомпозиция ошибок (TIDE):
    Разделяет ошибки на 4 категории:
      - Miss (FN): пропущенные объекты (ни одно предсказание не достигло IoU >= bg_iou)
      - Background FP (Bkg): ложные срабатывания на фоне (IoU < bg_iou со всеми GT)
      - Localization Error (Loc): объект обнаружен (bg_iou <= IoU < fg_iou), но рамка неточная
      - Duplicate FP (Dup): повторная рамка на GT-объект, который уже был сопоставлен (IoU >= fg_iou)
    """
    active_preds = sorted(
        [p for p in predictions if p["conf"] >= conf_thresh],
        key=lambda x: x["conf"],
        reverse=True,
    )

    matched_gt = {img_id: [False] * len(boxes) for img_id, boxes in ground_truths.items()}
    tp_count = 0
    loc_errors = 0
    dup_errors = 0
    bkg_errors = 0

    for pred in active_preds:
        img_id = pred["image_id"]
        gt_boxes = ground_truths.get(img_id, [])
        if not gt_boxes:
            bkg_errors += 1
            continue

        ious = [compute_iou(pred["box"], gbox) for gbox in gt_boxes]
        best_j = int(max(range(len(ious)), key=lambda i: ious[i]))
        best_iou = ious[best_j]

        if best_iou >= fg_iou:
            if not matched_gt[img_id][best_j]:
                matched_gt[img_id][best_j] = True
                tp_count += 1
            else:
                dup_errors += 1
        elif best_iou >= bg_iou:
            loc_errors += 1
        else:
            bkg_errors += 1

    miss_errors = sum(sum(1 for m in flags if not m) for flags in matched_gt.values())
    total_errors = miss_errors + bkg_errors + loc_errors + dup_errors

    def share(val: int) -> float:
        return round((val / total_errors) * 100.0, 2) if total_errors > 0 else 0.0

    return {
        "tide_tp": tp_count,
        "tide_miss_fn": miss_errors,
        "tide_bkg_fp": bkg_errors,
        "tide_loc_err": loc_errors,
        "tide_dup_fp": dup_errors,
        "tide_total_errors": total_errors,
        "tide_miss_share_pct": share(miss_errors),
        "tide_bkg_share_pct": share(bkg_errors),
        "tide_loc_share_pct": share(loc_errors),
        "tide_dup_share_pct": share(dup_errors),
    }
