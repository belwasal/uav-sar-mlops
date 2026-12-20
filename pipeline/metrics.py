import numpy as np
from collections import defaultdict

def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return inter_area / (area_a + area_b - inter_area + 1e-6)

def box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])

def compute_ap_at_iou(
    predictions: list[dict],
    ground_truths: dict[str, list[list[float]]],
    iou_thresh: float = 0.5,
    area_range: tuple[float, float] | None = None,
) -> float:
    """Расчёт Average Precision (101-point COCO interpolation) при заданном пороге IoU и диапазоне площадей."""
    filtered_gt = {}
    total_gt = 0
    for img_id, boxes in ground_truths.items():
        if area_range is None:
            valid = list(boxes)
        else:
            valid = [b for b in boxes if area_range[0] <= box_area(b) < area_range[1]]
        filtered_gt[img_id] = {"boxes": valid, "matched": [False] * len(valid)}
        total_gt += len(valid)

    if total_gt == 0:
        return 0.0

    sorted_preds = sorted(predictions, key=lambda x: x["conf"], reverse=True)
    tp = np.zeros(len(sorted_preds))
    fp = np.zeros(len(sorted_preds))

    for idx, pred in enumerate(sorted_preds):
        img_id = pred["image_id"]
        pbox = pred["box"]
        gt_entry = filtered_gt.get(img_id, {"boxes": [], "matched": []})
        best_iou = 0.0
        best_gt_idx = -1

        for j, gbox in enumerate(gt_entry["boxes"]):
            if gt_entry["matched"][j]:
                continue
            iou = compute_iou(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = j

        if best_iou >= iou_thresh and best_gt_idx != -1:
            gt_entry["matched"][best_gt_idx] = True
            tp[idx] = 1.0
        else:
            if area_range is None or (area_range[0] <= box_area(pbox) < area_range[1]):
                fp[idx] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / (total_gt + 1e-6)
    precisions = cum_tp / (cum_tp + cum_fp + 1e-6)

    recall_thresholds = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for r_th in recall_thresholds:
        p_above = precisions[recalls >= r_th]
        ap += np.max(p_above) if len(p_above) > 0 else 0.0
    return float(ap / 101.0)

def compute_coco_detection_metrics(predictions: list[dict], ground_truths: dict[str, list[list[float]]]) -> dict:
    """4.1. Стандартные метрики детекции: mAP@0.5, mAP@0.5:0.95, AP_small (адаптировано под 4K/HD кадры БПЛА: < 64x64 px)."""
    iou_thresholds = np.linspace(0.5, 0.95, 10)
    aps = [compute_ap_at_iou(predictions, ground_truths, iou_thresh=float(th)) for th in iou_thresholds]
    ap_50 = aps[0]
    map_50_95 = float(np.mean(aps))

    # Для аэросъёмки высокого разрешения малоразмерными считаем объекты с площадью < 64x64 = 4096 px^2 (при IoU=0.5)
    ap_small_50 = compute_ap_at_iou(predictions, ground_truths, iou_thresh=0.5, area_range=(0.0, 4096.0))
    return {
        "mAP_50": round(ap_50, 4),
        "mAP_50_95": round(map_50_95, 4),
        "AP_small": round(ap_small_50, 4),
    }

def compute_froc_metrics(
    predictions: list[dict],
    ground_truths: dict[str, list[list[float]]],
    num_images: int,
    iou_thresh: float = 0.3,
    fppi_points: tuple[float, ...] = (0.1, 0.5, 1.0),
    operating_conf: float = 0.25,
) -> dict:
    """4.2. Прикладные метрики поиска (SAR): FROC-кривая, Recall@FPPI и FP на 1000 кадров."""
    total_gt = sum(len(boxes) for boxes in ground_truths.values())
    if total_gt == 0 or num_images == 0:
        return {f"Recall_at_FPPI_{str(p).replace('.', '_')}": 0.0 for p in fppi_points} | {"FP_per_1000_frames": 0.0}

    sorted_preds = sorted(predictions, key=lambda x: x["conf"], reverse=True)
    matched_gt = {img_id: [False] * len(boxes) for img_id, boxes in ground_truths.items()}

    fppi_curve = [0.0]
    recall_curve = [0.0]
    tp_cum = 0
    fp_cum = 0

    for pred in sorted_preds:
        img_id = pred["image_id"]
        gt_boxes = ground_truths.get(img_id, [])
        best_iou = 0.0
        best_j = -1

        for j, gbox in enumerate(gt_boxes):
            if matched_gt[img_id][j]:
                continue
            iou = compute_iou(pred["box"], gbox)
            if iou > best_iou:
                best_iou = iou
                best_j = j

        if best_iou >= iou_thresh and best_j != -1:
            matched_gt[img_id][best_j] = True
            tp_cum += 1
        else:
            fp_cum += 1

        fppi_curve.append(fp_cum / num_images)
        recall_curve.append(tp_cum / total_gt)

    fppi_curve.append(max(fppi_curve[-1] + 1.0, max(fppi_points) + 1.0))
    recall_curve.append(recall_curve[-1])

    fppi_arr = np.array(fppi_curve)
    recall_arr = np.array(recall_curve)

    res = {}
    for pt in fppi_points:
        valid_recalls = recall_arr[fppi_arr <= pt]
        rec_val = float(np.max(valid_recalls)) if len(valid_recalls) > 0 else 0.0
        res[f"Recall_at_FPPI_{str(pt).replace('.', '_')}"] = round(rec_val, 4)

    op_preds = [p for p in sorted_preds if p["conf"] >= operating_conf]
    op_matched = {img_id: [False] * len(boxes) for img_id, boxes in ground_truths.items()}
    op_fp = 0
    for pred in op_preds:
        img_id = pred["image_id"]
        gt_boxes = ground_truths.get(img_id, [])
        best_iou, best_j = 0.0, -1
        for j, gbox in enumerate(gt_boxes):
            if not op_matched[img_id][j]:
                iou = compute_iou(pred["box"], gbox)
                if iou > best_iou:
                    best_iou, best_j = iou, j
        if best_iou >= iou_thresh and best_j != -1:
            op_matched[img_id][best_j] = True
        else:
            op_fp += 1

    res["FP_per_1000_frames"] = round((op_fp / num_images) * 1000.0, 2)
    return res

def compute_relative_robustness(
    predictions: list[dict],
    records: list[dict],
    iou_thresh: float = 0.3,
) -> dict:
    """4.3. Коэффициент относительной устойчивости (сложные условия / базовые условия)."""
    normal_ids = {r["id"] for r in records if r["category"] == "normal"}
    hard_ids = {r["id"] for r in records if r["category"].startswith("edge_") and r["expected_person"]}

    if not normal_ids or not hard_ids:
        return {"relative_robustness": 1.0, "recall_fppi1_normal": 0.0, "recall_fppi1_hard": 0.0}

    gt_normal = {r["id"]: r["boxes"] for r in records if r["id"] in normal_ids}
    gt_hard = {r["id"]: r["boxes"] for r in records if r["id"] in hard_ids}

    preds_normal = [p for p in predictions if p["image_id"] in normal_ids]
    preds_hard = [p for p in predictions if p["image_id"] in hard_ids]

    froc_norm = compute_froc_metrics(preds_normal, gt_normal, len(normal_ids), iou_thresh=iou_thresh)
    froc_hard = compute_froc_metrics(preds_hard, gt_hard, len(hard_ids), iou_thresh=iou_thresh)

    r_norm = froc_norm["Recall_at_FPPI_1_0"]
    r_hard = froc_hard["Recall_at_FPPI_1_0"]
    rel_rob = (r_hard / r_norm) if r_norm > 0 else 0.0

    return {
        "recall_fppi1_normal": r_norm,
        "recall_fppi1_hard": r_hard,
        "relative_robustness": round(rel_rob, 4),
    }

def _build_clusters(valid_records: list[dict]) -> dict[str, list[dict]]:
    """Группируем кадры в кластеры по flight_id (если задан) или по сценам (по 2 последовательных кадра)."""
    clusters = defaultdict(list)
    for idx, r in enumerate(valid_records):
        cid = r.get("flight_id") or f"scene_{idx // 2}"
        clusters[cid].append(r)
    return clusters

def cluster_bootstrap_ci(
    predictions: list[dict],
    records: list[dict],
    n_iterations: int = 50,
    seed: int = 42,
) -> dict:
    """4.4. Кластерный бутстрэп (n_iterations итераций) для 95% ДИ главной метрики Recall@FPPI=1.0."""
    rng = np.random.default_rng(seed)
    valid_records = [r for r in records if r["category"] != "invalid"]
    clusters = _build_clusters(valid_records)
    cluster_keys = list(clusters.keys())
    n_clusters = len(cluster_keys)

    preds_by_img = defaultdict(list)
    for p in predictions:
        preds_by_img[p["image_id"]].append(p)

    boot_scores = []
    for _ in range(n_iterations):
        sampled_keys = rng.choice(cluster_keys, size=n_clusters, replace=True)
        boot_gt = {}
        boot_preds = []
        img_counter = 0

        for ck in sampled_keys:
            for rec in clusters[ck]:
                pseudo_id = f"boot_{img_counter}"
                img_counter += 1
                boot_gt[pseudo_id] = rec["boxes"]
                for p in preds_by_img[rec["id"]]:
                    boot_preds.append({"image_id": pseudo_id, "box": p["box"], "conf": p["conf"]})

        froc = compute_froc_metrics(boot_preds, boot_gt, img_counter, fppi_points=(1.0,))
        boot_scores.append(froc["Recall_at_FPPI_1_0"])

    ci_low, ci_high = np.percentile(boot_scores, [2.5, 97.5])
    return {
        "Recall_at_FPPI_1_0_ci95_low": round(float(ci_low), 4),
        "Recall_at_FPPI_1_0_ci95_high": round(float(ci_high), 4),
        "bootstrap_iterations": n_iterations,
    }

def paired_bootstrap_diff(
    preds_model_a: list[dict],
    preds_model_b: list[dict],
    records: list[dict],
    n_iterations: int = 50,
    seed: int = 42,
) -> dict:
    """4.4. Парный бутстрэп разности (Model B - Model A) на одних и тех же кластерах (по Recall@FPPI=1.0 и mAP@0.5, в п.п.)."""
    rng = np.random.default_rng(seed)
    valid_records = [r for r in records if r["category"] != "invalid"]
    clusters = _build_clusters(valid_records)
    cluster_keys = list(clusters.keys())
    n_clusters = len(cluster_keys)
    pa_by_img = defaultdict(list)
    for p in preds_model_a:
        pa_by_img[p["image_id"]].append(p)
        pb_by_img = defaultdict(list)
    for p in preds_model_b:
        pb_by_img[p["image_id"]].append(p)
        diffs_recall_pp = []
        diffs_map_pp = []
    for _ in range(n_iterations):
        sampled_keys = rng.choice(cluster_keys, size=n_clusters, replace=True)
        boot_gt = {}
        boot_pa, boot_pb = [], []
        idx = 0
    for ck in sampled_keys:
        for rec in clusters[ck]:
            pid = f"p_{idx}"
            idx += 1
            boot_gt[pid] = rec["boxes"]
    for p in pa_by_img[rec["id"]]:
        boot_pa.append({"image_id": pid, "box": p["box"], "conf": p["conf"]})
    for p in pb_by_img[rec["id"]]:
        boot_pb.append({"image_id": pid, "box": p["box"], "conf": p["conf"]})
        rec_a = compute_froc_metrics(boot_pa, boot_gt, idx, fppi_points=(1.0,))["Recall_at_FPPI_1_0"]
        rec_b = compute_froc_metrics(boot_pb, boot_gt, idx, fppi_points=(1.0,))["Recall_at_FPPI_1_0"]
        diffs_recall_pp.append((rec_b - rec_a) * 100.0)
        map_a = compute_ap_at_iou(boot_pa, boot_gt, iou_thresh=0.5)
        map_b = compute_ap_at_iou(boot_pb, boot_gt, iou_thresh=0.5)
        diffs_map_pp.append((map_b - map_a) * 100.0)
        r_low, r_high = np.percentile(diffs_recall_pp, [2.5, 97.5])
        m_low, m_high = np.percentile(diffs_map_pp, [2.5, 97.5])
    return {
        "recall_fppi1_diff_pp": round(float(np.mean(diffs_recall_pp)), 2),
        "recall_fppi1_ci95_pp": [round(float(r_low), 2), round(float(r_high), 2)],
        "recall_p_value": round(float(np.mean(np.array(diffs_recall_pp) <= 0.0)), 4),
        "map50_diff_pp": round(float(np.mean(diffs_map_pp)), 2),
        "map50_ci95_pp": [round(float(m_low), 2), round(float(m_high), 2)],
        "map50_p_value": round(float(np.mean(np.array(diffs_map_pp) <= 0.0)), 4),
            }
