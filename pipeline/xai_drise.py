from pathlib import Path
import cv2
import numpy as np
from pipeline.metrics import compute_iou


def generate_drise_saliency(
    detector,
    image_path: str | Path,
    target_box: list[int],
    n_masks: int = 80,
    grid_size: int = 12,
    prob_keep: float = 0.5,
    seed: int = 42,
) -> np.ndarray:
    """
    6.2. Причинные карты значимости (D-RISE) для детектора как «чёрного ящика».
    Возвращает нормализованную карту значимости [0..1] размером (H, W).
    """
    rng = np.random.default_rng(seed)
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {image_path}")

    orig_h, orig_w = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized_base = cv2.resize(img_rgb, (detector.imgsz, detector.imgsz)).astype(np.float32) / 255.0

    saliency_map = np.zeros((detector.imgsz, detector.imgsz), dtype=np.float32)
    # Расширенная сетка для случайного сдвига (как в оригинальной статье D-RISE)
    cell_h = detector.imgsz / grid_size
    cell_w = detector.imgsz / grid_size

    # Временно снижаем порог, чтобы ловить даже ослабленные предсказания под маской
    orig_conf = detector.conf_threshold
    detector.conf_threshold = 0.05

    try:
        for _ in range(n_masks):
            small_mask = (rng.random((grid_size + 1, grid_size + 1)) < prob_keep).astype(np.float32)
            up_mask = cv2.resize(
                small_mask,
                (int(detector.imgsz + cell_w), int(detector.imgsz + cell_h)),
                interpolation=cv2.INTER_LINEAR,
            )
            shift_y = int(rng.integers(0, max(1, int(cell_h))))
            shift_x = int(rng.integers(0, max(1, int(cell_w))))
            mask = up_mask[shift_y : shift_y + detector.imgsz, shift_x : shift_x + detector.imgsz]

            masked_img = resized_base * mask[..., None]
            blob = np.transpose(masked_img, (2, 0, 1))[None, ...].astype(np.float32)
            outputs = detector.session.run(None, {detector.input_name: blob})[0]
            preds = detector._postprocess(outputs, orig_w, orig_h)

            # Вес маски w_i = max_{pred} (IoU(target_box, pred_box) * pred_conf)
            weight = 0.0
            for p in preds:
                score = compute_iou(target_box, p["box"]) * p["conf"]
                if score > weight:
                    weight = score

            saliency_map += weight * mask
    finally:
        detector.conf_threshold = orig_conf

    saliency_full = cv2.resize(saliency_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    s_min, s_max = float(saliency_full.min()), float(saliency_full.max())
    if s_max - s_min > 1e-8:
        saliency_full = (saliency_full - s_min) / (s_max - s_min)
    else:
        saliency_full = np.zeros((orig_h, orig_w), dtype=np.float32)
    return saliency_full


def evaluate_xai_metrics(
    detector,
    image_path: str | Path,
    target_box: list[int],
    saliency_map: np.ndarray,
    steps: int = 10,
    save_overlay_path: str | Path | None = None,
) -> dict:
    """
    6.3. Количественная валидация объяснений:
      - gt_saliency_share: доля энергии карты значимости внутри GT-бокса
      - deletion_auc: площадь под кривой падения score при удалении самых значимых пикселей (чем ниже, тем лучше)
      - insertion_auc: площадь под кривой роста score при добавлении значимых пикселей (чем выше, тем лучше)
    """
    img = cv2.imread(str(image_path))
    orig_h, orig_w = img.shape[:2]

    # 1. Доля значимости внутри GT-бокса
    x1, y1, x2, y2 = target_box
    total_energy = float(np.sum(saliency_map)) + 1e-8
    inside_energy = float(np.sum(saliency_map[y1:y2, x1:x2]))
    gt_saliency_share = inside_energy / total_energy

    # Подготовка к Deletion / Insertion в пространстве входа модели
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    base_resized = cv2.resize(img_rgb, (detector.imgsz, detector.imgsz)).astype(np.float32) / 255.0
    blurred_resized = cv2.GaussianBlur(base_resized, (31, 31), 0)
    sal_resized = cv2.resize(saliency_map, (detector.imgsz, detector.imgsz))

    # Сортируем пиксели от самых значимых к наименее значимым
    flat_indices = np.argsort(sal_resized.reshape(-1))[::-1]
    total_pixels = len(flat_indices)

    orig_conf = detector.conf_threshold
    detector.conf_threshold = 0.01

    def get_target_score(img_arr: np.ndarray) -> float:
        blob = np.transpose(img_arr, (2, 0, 1))[None, ...].astype(np.float32)
        outputs = detector.session.run(None, {detector.input_name: blob})[0]
        preds = detector._postprocess(outputs, orig_w, orig_h)
        best = 0.0
        for p in preds:
            s = compute_iou(target_box, p["box"]) * p["conf"]
            if s > best:
                best = s
        return best

    del_scores = []
    ins_scores = []
    fractions = np.linspace(0.0, 1.0, steps + 1)

    try:
        for frac in fractions:
            k = int(frac * total_pixels)
            mask_flat = np.zeros(total_pixels, dtype=np.float32)
            if k > 0:
                mask_flat[flat_indices[:k]] = 1.0
            top_mask = mask_flat.reshape(detector.imgsz, detector.imgsz)[..., None]

            # Deletion: заменяем топ-k значимых пикселей размытием
            del_img = base_resized * (1.0 - top_mask) + blurred_resized * top_mask
            del_scores.append(get_target_score(del_img))

            # Insertion: на размытый фон добавляем топ-k значимых пикселей
            ins_img = blurred_resized * (1.0 - top_mask) + base_resized * top_mask
            ins_scores.append(get_target_score(ins_img))
    finally:
        detector.conf_threshold = orig_conf

    # Интегрируем по правилу трапеций
    deletion_auc = float(np.trapezoid(del_scores, fractions)) if hasattr(np, "trapezoid") else float(np.trapz(del_scores, fractions))
    insertion_auc = float(np.trapezoid(ins_scores, fractions)) if hasattr(np, "trapezoid") else float(np.trapz(ins_scores, fractions))

    if save_overlay_path is not None:
        out_p = Path(save_overlay_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        heatmap = cv2.applyColorMap(np.uint8(255 * saliency_map), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img, 0.55, heatmap, 0.45, 0)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imwrite(str(out_p), overlay)

    return {
        "gt_saliency_share": round(gt_saliency_share, 4),
        "deletion_auc": round(deletion_auc, 4),
        "insertion_auc": round(insertion_auc, 4),
    }
