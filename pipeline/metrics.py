import numpy as np

def _box_iou_xywh(b1: list[float], b2: list[float]) -> float:
    """IoU для нормализованных рамок [xc, yc, w, h]."""
    x1_min, y1_min = b1[0] - b1[2] / 2, b1[1] - b1[3] / 2
    x1_max, y1_max = b1[0] + b1[2] / 2, b1[1] + b1[3] / 2
    x2_min, y2_min = b2[0] - b2[2] / 2, b2[1] - b2[3] / 2
    x2_max, y2_max = b2[0] + b2[2] / 2, b2[1] + b2[3] / 2

    inter_w = max(0.0, min(x1_max, x2_max) - max(x1_min, x2_min))
    inter_h = max(0.0, min(y1_max, y2_max) - max(y1_min, y2_min))
    inter_area = inter_w * inter_h

    area1 = max(0.0, b1[2] * b1[3])
    area2 = max(0.0, b2[2] * b2[3])
    union = area1 + area2 - inter_area
    return inter_area / union if union > 0 else 0.0

def compute_tide_errors(predictions: list[dict], cases_map: dict, low_th: float = 0.25) -> dict:
    """Декомпозиция ошибок детектора по методологии TIDE: Miss, Bkg, Loc, Dupe."""
    miss_count = 0
    bkg_count = 0
    loc_count = 0
    dupe_count = 0
    total_gt = 0

    for pred in predictions:
        cid = pred["id"]
        case = cases_map[cid]
        if case["category"] == "invalid":
            continue

        gts = case.get("gt_boxes", [])
        total_gt += len(gts)
        dets = [d for d in pred.get("pred_boxes", []) if d["conf"] >= low_th]
        dets.sort(key=lambda x: x["conf"], reverse=True)

        gt_matched = [False] * len(gts)

        for det in dets:
            if not gts:
                bkg_count += 1
                continue

            ious = [_box_iou_xywh(det["bbox_norm"], g) for g in gts]
            best_idx = int(np.argmax(ious))
            best_iou = ious[best_idx]

            if best_iou >= 0.50:
                if not gt_matched[best_idx]:
                    gt_matched[best_idx] = True
                else:
                    dupe_count += 1
            elif best_iou >= 0.10:
                loc_count += 1
            else:
                bkg_count += 1

        miss_count += sum(1 for m in gt_matched if not m)

    return {
        "total_gt_objects": total_gt,
        "tide_miss": miss_count,
        "tide_bkg": bkg_count,
        "tide_loc": loc_count,
        "tide_dupe": dupe_count,
    }

def compute_froc_and_ap50(predictions: list[dict], cases_map: dict, iou_th: float = 0.50) -> tuple[float, dict, list[dict]]:
    """Расчет AP50, Recall@FPPI и точек FROC-кривой."""
    all_dets = []
    total_gt = 0
    valid_frames = 0
    gt_matched = {}

    for pred in predictions:
        cid = pred["id"]
        case = cases_map[cid]
        if case["category"] == "invalid":
            continue
        valid_frames += 1
        gts = case.get("gt_boxes", [])
        total_gt += len(gts)
        gt_matched[cid] = [False] * len(gts)
        for det in pred.get("pred_boxes", []):
            all_dets.append((det["conf"], cid, det["bbox_norm"]))

    if total_gt == 0 or not all_dets or valid_frames == 0:
        return 0.0, {"recall_at_fppi_0.1": 0.0, "recall_at_fppi_0.5": 0.0, "recall_at_fppi_1.0": 0.0}, []

    all_dets.sort(key=lambda x: x[0], reverse=True)
    tp = np.zeros(len(all_dets))
    fp = np.zeros(len(all_dets))

    for i, (_, cid, pbox) in enumerate(all_dets):
        gts = cases_map[cid].get("gt_boxes", [])
        best_iou = 0.0
        best_idx = -1
        for j, gbox in enumerate(gts):
            iou = _box_iou_xywh(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_idx = j
        if best_iou >= iou_th and best_idx >= 0 and not gt_matched[cid][best_idx]:
            tp[i] = 1.0
            gt_matched[cid][best_idx] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / total_gt
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    fppi_curve = cum_fp / valid_frames

    ap = 0.0
    for r_th in np.linspace(0.0, 1.0, 101):
        p_at_r = precisions[recalls >= r_th]
        ap += np.max(p_at_r) if len(p_at_r) > 0 else 0.0
    ap50 = float(ap / 101.0)

    recall_at_fppi = {}
    for target_fppi in (0.1, 0.5, 1.0):
        valid_idx = np.where(fppi_curve <= target_fppi)[0]
        val = float(np.max(recalls[valid_idx])) if len(valid_idx) > 0 else 0.0
        recall_at_fppi[f"recall_at_fppi_{target_fppi}"] = round(val, 4)

    froc_points = [
        {
            "conf": round(float(all_dets[i][0]), 4),
            "fppi": round(float(fppi_curve[i]), 4),
            "recall": round(float(recalls[i]), 4),
        }
        for i in range(len(all_dets))
    ]
    return ap50, recall_at_fppi, froc_points

def compute_risk_coverage_curve(predictions: list[dict], cases: list[dict]) -> list[dict]:
    """Кривая Risk-Coverage для 3-поточного отбора при переборе порога safe_reject."""
    cases_map = {c["id"]: c for c in cases}
    valid_pairs = [
        (pred, cases_map[pred["id"]])
        for pred in predictions
        if cases_map[pred["id"]]["category"] != "invalid"
    ]
    n_valid = len(valid_pairs)
    if n_valid == 0:
        return []

    curve = []
    for th in [0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 0.65, 0.80]:
        rejected = 0
        missed_people = 0
        for pred, case in valid_pairs:
            if pred.get("max_conf", 0.0) < th:
                rejected += 1
                if case["expected_has_person"]:
                    missed_people += 1
        coverage = rejected / n_valid
        risk = missed_people / rejected if rejected > 0 else 0.0
        curve.append({
            "low_threshold": th,
            "safe_reject_coverage": round(coverage, 4),
            "risk_missed_rate": round(risk, 4),
            "missed_frames": missed_people,
            "rejected_frames": rejected,
        })
    return curve

def compute_sar_metrics(predictions: list[dict], cases: list[dict], low_th: float = 0.25) -> dict:
    """Полный расчет метрик ВКР (AP50, FROC, FPPI, TIDE, ECE, Risk-Coverage) + метрики сервиса."""
    cases_map = {c["id"]: c for c in cases}

    tp = fp = fn = tn = 0
    invalid_total = invalid_ok = 0
    routed_to_human = valid_total = 0
    safe_rejected = missed_in_safe_reject = 0
    false_alarm_boxes = 0

    latencies = []
    confidences = []
    accuracies = []

    for pred in predictions:
        case = cases_map[pred["id"]]

        if case["category"] == "invalid":
            invalid_total += 1
            if pred["route"] == "error":
                invalid_ok += 1
            continue

        valid_total += 1
        latencies.append(pred["latency_ms"])

        if pred["route"] in ("priority_review", "manual_review"):
            routed_to_human += 1

        gt = bool(case["expected_has_person"])
        has_person = bool(pred["has_person_pred"])

        if gt and has_person:
            tp += 1
        elif not gt and has_person:
            fp += 1
        elif gt and not has_person:
            fn += 1
        else:
            tn += 1

        if pred["route"] == "safe_reject":
            safe_rejected += 1
            if gt:
                missed_in_safe_reject += 1

        gts = case.get("gt_boxes", [])
        for det in pred.get("pred_boxes", []):
            if det["conf"] < low_th:
                continue
            if not any(_box_iou_xywh(det["bbox_norm"], g) >= 0.50 for g in gts):
                false_alarm_boxes += 1

        max_conf = float(pred.get("max_conf", 0.0))
        confidences.append(max_conf)
        accuracies.append(1.0 if (gt == has_person) else 0.0)

    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    false_reject_rate = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    fppi = false_alarm_boxes / valid_total if valid_total > 0 else 0.0
    operator_workload = routed_to_human / valid_total if valid_total > 0 else 0.0
    safe_reject_rate = safe_rejected / valid_total if valid_total > 0 else 0.0
    risk_in_safe_reject = missed_in_safe_reject / safe_rejected if safe_rejected > 0 else 0.0
    invalid_handled = invalid_ok / invalid_total if invalid_total > 0 else 1.0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    ap50, recall_at_fppi, _ = compute_froc_and_ap50(predictions, cases_map, iou_th=0.50)
    tide = compute_tide_errors(predictions, cases_map, low_th=low_th)
    ece = _compute_ece(np.array(confidences), np.array(accuracies))

    return {
        "ap50": round(ap50, 4),
        **recall_at_fppi,
        "fppi": round(fppi, 4),
        "recall_person": round(recall, 4),
        "precision_alert": round(precision, 4),
        "false_reject_rate": round(false_reject_rate, 4),
        "operator_workload_rate": round(operator_workload, 4),
        "safe_reject_rate": round(safe_reject_rate, 4),
        "risk_in_safe_reject": round(risk_in_safe_reject, 4),
        "ece": round(ece, 4),
        **tide,
        "invalid_handled_rate": round(invalid_handled, 4),
        "avg_latency_ms": round(avg_latency, 2),
    }

def _compute_ece(confidences: np.ndarray, accuracies: np.ndarray, n_bins: int = 5) -> float:
    if len(confidences) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            ece += np.abs(np.mean(confidences[mask]) - np.mean(accuracies[mask])) * np.mean(mask)
    return float(ece)
