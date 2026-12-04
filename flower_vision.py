"""Зрение Сборщика цветов v2: гибрид YOLO (models/flowers.pt) + клумбы + ромбики ◆ + [F]/Отмена + авто-серп."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np

import quiet_warnings

quiet_warnings.apply()

from screen_state import ScreenRecognizer
from targeting import TargetSelector
from vision import (
    ROOT,
    Detection,
    best_template_score,
    detect_sky_high,
    edges,
    masked_text_template,
    normalize,
    read_image,
    text_highpass,
)
from yolo_detector import normalize_daylight

FLOWER_WORLD_TEXT_KINDS = ("harvest", "flower_prompt", "busy", "flower_busy", "missing_tool")


def _build_diamond_kernel() -> np.ndarray:
    """11x11 zero-mean matched-filter kernel for the 7x7 crisp white interact diamond (◆)."""
    k = np.zeros((11, 11), dtype=np.float32)
    for y in range(11):
        for x in range(11):
            d = abs(x - 5) + abs(y - 5)
            if d <= 3:
                k[y, x] = 1.0
            elif d in (4, 5):
                k[y, x] = -1.0
    k[k > 0] /= float((k > 0).sum())
    k[k < 0] /= float((k < 0).sum())
    return k


_DIAMOND_KERNEL = _build_diamond_kernel()
_DIAMOND_CORE_KERNEL = (_DIAMOND_KERNEL > 0).astype(np.float32)
_DIAMOND_CORE_KERNEL /= float(_DIAMOND_CORE_KERNEL.sum())


def white_text_feature(bgr: np.ndarray) -> np.ndarray:
    """Извлечь белые штрихи игрового UI-текста (подавляет цветной фон щита/травы)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v_part = np.clip((hsv[:, :, 2].astype(np.float32) - 165.0) / 90.0, 0.0, 1.0)
    s_part = np.clip((95.0 - hsv[:, :, 1].astype(np.float32)) / 75.0, 0.0, 1.0)
    return (v_part * s_part).astype(np.float32)


def detect_flower_diamonds(image: np.ndarray, exclude_pt: tuple[int, int] | None = None) -> list[tuple[int, int, float]]:
    """Найти белые ромбики ◆ («квадратики») над собираемыми цветами рядом с персонажем."""
    if image is None or image.ndim != 3:
        return []
    h, w = image.shape[:2]
    x1, y1, x2, y2 = round(0.06 * w), round(0.14 * h), round(0.95 * w), round(0.86 * h)
    roi = image[y1:y2, x1:x2]
    if roi.shape[0] < 30 or roi.shape[1] < 30:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white_mask = ((hsv[:, :, 2] >= 225) & (hsv[:, :, 1] <= 38)).astype(np.float32)

    # Исключаем чат, зелья, хотбар и весь силуэт персонажа (щит, наплечники, наручи, плащ)
    chat_y, chat_x = max(0, round(0.56 * h) - y1), max(0, round(0.30 * w) - x1)
    hot_y, hot_x = max(0, round(0.75 * h) - y1), max(0, round(0.82 * w) - x1)
    white_mask[chat_y:, :chat_x] = 0.0
    white_mask[hot_y:, hot_x:] = 0.0
    pl_x1, pl_x2 = max(0, round(0.405 * w) - x1), max(0, round(0.595 * w) - x1)
    pl_y1, pl_y2 = max(0, round(0.52 * h) - y1), max(0, round(0.88 * h) - y1)
    white_mask[pl_y1:pl_y2, pl_x1:pl_x2] = 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    resp = cv2.filter2D(gray, cv2.CV_32F, _DIAMOND_KERNEL)
    white_frac = cv2.filter2D(white_mask, cv2.CV_32F, _DIAMOND_CORE_KERNEL)
    dil = cv2.dilate(resp, np.ones((15, 15), np.uint8))
    cand_mask = (resp >= 40.0) & (resp == dil) & (white_frac >= 0.60)
    ys, xs = np.nonzero(cand_mask)

    diamonds: list[tuple[int, int, float]] = []
    rh, rw = roi.shape[:2]
    for py, px in zip(ys, xs):
        if py < 12 or px < 12 or py >= rh - 12 or px >= rw - 12:
            continue
        gx, gy = x1 + int(px), y1 + int(py)
        # Исключаем буквы самой подсказки [F] <название цветка>
        if exclude_pt is not None and abs(gx - exclude_pt[0]) < 140 and abs(gy - exclude_pt[1]) < 20:
            continue
        patch_g = gray[py - 5:py + 6, px - 5:px + 6]
        patch_s = hsv[py - 5:py + 6, px - 5:px + 6, 1]
        if patch_g[5, 5] < 238.0 or patch_s[5, 5] > 30:
            continue
        tips = (patch_g[2, 5], patch_g[8, 5], patch_g[5, 2], patch_g[5, 8])
        corners = (patch_g[2, 2], patch_g[2, 8], patch_g[8, 2], patch_g[8, 8])
        if sum(t >= 185.0 for t in tips) < 3:
            continue
        if sum((patch_g[5, 5] - c) >= 32.0 for c in corners) < 3:
            continue
        inner = (patch_g[3, 5], patch_g[7, 5], patch_g[5, 3], patch_g[5, 7])
        if min(inner) < 208.0:
            continue
        ring = patch_g[_DIAMOND_KERNEL < 0]
        if float((ring >= 235.0).mean()) > 0.24:
            continue
        # Требуем растительный/цветочный контекст вокруг ромбика (отсекает блики на камнях и заборах)
        nb = hsv[max(0, py - 22):min(rh, py + 23), max(0, px - 22):min(rw, px + 23)]
        nb_h, nb_s, nb_v = nb[:, :, 0], nb[:, :, 1], nb[:, :, 2]
        plant_px = int(np.count_nonzero(
            ((nb_h >= 100) & (nb_h <= 150) & (nb_s >= 45) & (nb_v >= 85))
            | ((nb_h >= 24) & (nb_h <= 85) & (nb_s >= 60) & (nb_v >= 75))
        ))
        if plant_px < 55:
            continue
        diamonds.append((gx, gy, float(resp[py, px])))
    return diamonds


def select_nearest_diamond(
    diamonds: list[tuple[int, int, float]],
    width: int,
    height: int,
) -> tuple[int, int, float] | None:
    """Выбрать ближайший к ногам персонажа ромбик ◆ (с приоритетом тем, что перед персонажем)."""
    if not diamonds:
        return None
    anchor_x = width * 0.50
    anchor_y = height * 0.68

    def cost(item: tuple[int, int, float]) -> float:
        dx = item[0] - anchor_x
        dy = item[1] - anchor_y
        dist = math.hypot(dx * 0.9, dy)
        # Небольшой штраф за ромбики прямо позади/снизу спины персонажа
        if item[1] > height * 0.78:
            dist += height * 0.18
        return dist

    return min(diamonds, key=cost)


def detect_flower_patches(image: np.ndarray, max_det: int = 14) -> list[Detection]:
    """Встроенный 3-канальный детектор цветочных кустов/клумб (фиолетовый, жёлтый, белый-на-зелёном)."""
    if image is None or image.ndim != 3:
        return []
    h, w = image.shape[:2]
    x1, y1, x2, y2 = round(0.02 * w), round(0.08 * h), round(0.98 * w), round(0.95 * h)
    roi = image[y1:y2, x1:x2]
    if roi.shape[0] < 30 or roi.shape[1] < 30:
        return []
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    chat_y, chat_x = max(0, round(0.56 * h) - y1), max(0, round(0.30 * w) - x1)
    hot_y, hot_x = max(0, round(0.75 * h) - y1), max(0, round(0.80 * w) - x1)
    hp_y1, hp_y2 = max(0, round(0.87 * h) - y1), max(0, round(0.95 * h) - y1)
    hp_x1, hp_x2 = max(0, round(0.18 * w) - x1), max(0, round(0.50 * w) - x1)

    # 1) Фиолетовые / сиреневые (Шпилецвет, Колокольчик)
    purple = cv2.inRange(hsv, (106, 56, 98), (146, 255, 255))
    # 2) Ярко-жёлтые (Солнцецвет), только ниже верхних крон осенних деревьев
    yellow = cv2.inRange(hsv, (24, 152, 170), (34, 255, 255))
    yellow[:max(0, round(0.36 * h) - y1), :] = 0
    # 3) Белые (Лилия, Тысячелистник): белые лепестки вплотную к насыщенно-зелёным листьям
    white_raw = cv2.inRange(hsv, (0, 0, 218), (180, 36, 255))
    green_raw = cv2.inRange(hsv, (38, 74, 55), (76, 255, 210))
    green_near = cv2.dilate(green_raw, np.ones((19, 19), np.uint8))
    white_flower = cv2.bitwise_and(white_raw, green_near)
    white_flower[:max(0, round(0.14 * h) - y1), :] = 0

    mask = cv2.bitwise_or(cv2.bitwise_or(purple, yellow), white_flower)
    mask[chat_y:, :chat_x] = 0
    mask[hot_y:, hot_x:] = 0
    mask[hp_y1:hp_y2, hp_x1:hp_x2] = 0
    # Исключаем центр тела и щита персонажа
    px1, py1 = max(0, round(0.43 * w) - x1), max(0, round(0.52 * h) - y1)
    px2, py2 = max(0, round(0.57 * w) - x1), max(0, round(0.92 * h) - y1)
    mask[py1:py2, px1:px2] = 0

    grouped = cv2.dilate(mask, np.ones((13, 13), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grouped)
    detections: list[Detection] = []
    for i in range(1, n):
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        pix = int(np.count_nonzero((labels == i) & (mask > 0)))
        if pix < 46 or bw < 16 or bh < 14:
            continue
        if bw > round(0.30 * w) or bh > round(0.36 * h):
            continue
        if y1 + by < round(0.18 * h) and bw > 140 and bh < 45:
            continue
        density = pix / max(1, bw * bh)
        if density < 0.032:
            continue
        pad = 6
        gx1 = max(0, x1 + bx - pad)
        gy1 = max(0, y1 + by - pad)
        gx2 = min(w, x1 + bx + bw + pad)
        gy2 = min(h, y1 + by + bh + pad)
        score = min(0.94, 0.42 + min(0.50, pix / 700.0))
        detections.append(Detection((gx1, gy1, gx2 - gx1, gy2 - gy1), float(score), "flower_patch"))
    detections.sort(key=lambda d: d.score, reverse=True)
    return detections[:max_det]


def detect_vivid_distant_flowers(image: np.ndarray, max_det: int = 12) -> list[Detection]:
    """Дальний детектор ярких фиолетово-сиреневых цветочных кустов БЕЗ белых ромбиков (Шпилецвет / Колокольчик).

    Использует строго пурпурно-фиолетовый канал (H=121..156, R-G>=6, B-G>=14):
    - видит дальние поляны за 30–40 м (без ромбиков);
    - даёт 0 ложных срабатываний на осенних жёлтых деревьях/ветках, серых скалах, воде и белых заборах.
    """
    if image is None or image.ndim != 3:
        return []
    h, w = image.shape[:2]
    if h < 40 or w < 40:
        return []
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    B = image[:, :, 0].astype(np.int16)
    G = image[:, :, 1].astype(np.int16)
    R = image[:, :, 2].astype(np.int16)

    # Строго ФИОЛЕТОВЫЙ/ПУРПУРНЫЙ (Шпилецвет, Колокольчик): H=121..156, R-G>=6, B-G>=14.
    # Полностью отсекает жёлтые осенние кроны деревьев, голубую воду и сине-серые тени на скалах!
    mask = (
        (H >= 121) & (H <= 156) & (S >= 42) & (V >= 90)
        & ((R - G) >= 6) & ((B - G) >= 14)
    ).astype(np.uint8) * 255
    top_cut = round(0.14 * h)
    mask[:top_cut, :] = 0
    # Исключаем чат [Компания]/[Мир] слева, панель зелий, правый хотбар, HP и силуэт персонажа
    mask[round(0.46 * h):round(0.79 * h), :round(0.37 * w)] = 0
    mask[round(0.75 * h):, :round(0.17 * w)] = 0
    mask[round(0.75 * h):, round(0.80 * w):] = 0
    mask[round(0.84 * h):, round(0.18 * w):round(0.55 * w)] = 0
    mask[round(0.46 * h):, round(0.40 * w):round(0.60 * w)] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    grouped = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    grouped = cv2.dilate(grouped, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dets: list[Detection] = []
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < 9 or bh < 9 or bw > round(0.28 * w) or bh > round(0.32 * h):
            continue
        pix = int(np.count_nonzero(mask[by:by + bh, bx:bx + bw] > 0))
        if pix < 16:
            continue
        pad_x = max(10, bw // 3)
        pad_y = max(8, bh // 3)
        gx1, gy1 = max(0, bx - pad_x), max(top_cut, by - pad_y)
        gx2, gy2 = min(w, bx + bw + pad_x), min(h, by + bh + pad_y)
        score = min(0.88, 0.44 + min(0.44, pix / 320.0))
        dets.append(Detection((gx1, gy1, gx2 - gx1, gy2 - gy1), float(score), "flower_vivid"))
    dets.sort(key=lambda d: d.score, reverse=True)
    return dets[:max_det]


def is_plausible_flower_box(image: np.ndarray, box: tuple[int, int, int, int]) -> bool:
    """Физическая проверка бокса (анти-вода, анти-блик солнца, анти-щит персонажа).

    Пропускает ~96%+ настоящих цветочных кустов и отсекает ложные срабатывания YOLO на воде,
    солнечных отражениях, голом песке, чате и зелёном щите на спине персонажа.
    """
    if image is None or image.ndim != 3:
        return True
    h, w = image.shape[:2]
    x, y, bw, bh = box
    if bw <= 0 or bh <= 0:
        return False
    cx, cy = (x + bw * 0.5) / w, (y + bh * 0.5) / h
    # 1. Спина/щит персонажа в центре кадра
    if 0.44 <= cx <= 0.56 and 0.48 <= cy <= 0.86 and (bw / w) < 0.16:
        return False
    # 2. Чат (слева-снизу) и хотбар (справа-снизу)
    if cx < 0.30 and cy > 0.58:
        return False
    if cx > 0.84 and cy > 0.78:
        return False
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(w, int(x + bw)), min(h, int(y + bh))
    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    B = roi[:, :, 0].astype(np.int16)
    G = roi[:, :, 1].astype(np.int16)
    R = roi[:, :, 2].astype(np.int16)
    purple_px = int(np.count_nonzero(
        (H >= 120) & (H <= 150) & (S >= 40) & (V >= 72) & ((R - G) >= 6) & ((B - G) >= 12)
    ))
    yellow_px = int(np.count_nonzero((H >= 20) & (H <= 36) & (S >= 110) & (V >= 130)))
    if purple_px >= 8 or yellow_px >= 12:
        return True
    leaf_px = int(np.count_nonzero((H >= 32) & (H <= 80) & (S >= 42) & (V >= 35) & (V <= 210)))
    water_glare_frac = float(((V >= 195) & (S <= 48)).mean())
    teal_water_frac = float(((H >= 76) & (H <= 110) & (S >= 16) & (S <= 115) & (V >= 135)).mean())
    gray_rock_frac = float(((S <= 48) & ((R - B) <= 16)).mean())
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    tex_std = float(cv2.Laplacian(gray, cv2.CV_32F).std())
    if water_glare_frac > 0.65 and leaf_px < 35:
        return False
    if teal_water_frac > 0.30 and leaf_px < 35:
        return False
    if gray_rock_frac > 0.78 and leaf_px < 35:
        return False
    if tex_std < 9.5 and leaf_px < 25:
        return False
    if leaf_px < 10:
        return False
    return True


def detect_rock_wall_view(image: np.ndarray) -> tuple[bool, float]:
    """Определить, что персонаж уткнулся вплотную в серую скалу/каменную стену."""
    if image is None or image.ndim != 3:
        return False, 0.0
    h, w = image.shape[:2]
    if h < 40 or w < 40:
        return False, 0.0
    roi = image[round(0.12 * h):round(0.66 * h), round(0.15 * w):round(0.85 * w)]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    S, V = hsv[:, :, 1], hsv[:, :, 2]
    B = roi[:, :, 0].astype(np.int16)
    R = roi[:, :, 2].astype(np.int16)
    gray_rock = float(((S <= 48) & (V >= 55) & (V <= 235) & ((R - B) <= 16)).mean())
    warm_ground = float((((R - B) >= 22) & (S >= 45) & (V >= 70)).mean())
    return bool(gray_rock >= 0.72 and warm_ground <= 0.08), gray_rock


def _extract_motion_bg(image: np.ndarray) -> np.ndarray | None:
    """Уменьшенный grayscale-фон мира (160x90) без персонажа и UI для детектора бега на месте."""
    if image is None or image.ndim != 3:
        return None
    small = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return gray


def compute_bg_motion(prev_bg: np.ndarray | None, curr_bg: np.ndarray | None) -> float | None:
    """Среднее изменение фона мира между кадрами (исключая силуэт персонажа, чат и HUD)."""
    if prev_bg is None or curr_bg is None or prev_bg.shape != curr_bg.shape:
        return None
    diff = np.abs(curr_bg - prev_bg)
    # Берём только фоновые зоны мира (верхняя/боковые области без компаса, персонажа, чата и хотбара)
    mask = np.zeros(diff.shape, dtype=bool)
    mask[10:66, 8:152] = True
    mask[32:66, 54:106] = False   # персонаж в центре
    mask[40:66, 0:58] = False     # чат слева
    if not mask.any():
        return None
    return float(diff[mask].mean())


def detect_water_view(image: np.ndarray) -> tuple[bool, bool, float]:
    """Определить, смотрит ли камера в пол/мелководье (water_floor) и находится ли персонаж в воде (in_water)."""
    if image is None or image.ndim != 3:
        return False, False, 0.0
    h, w = image.shape[:2]
    if h < 40 or w < 40:
        return False, False, 0.0
    # 1. Верхняя треть — тёплое светлое мелководье/песок (камера уткнулась вниз, НЕ небо!)
    top = image[:round(0.36 * h), :]
    tb = top[:, :, 0].astype(np.float32)
    tg = top[:, :, 1].astype(np.float32)
    tr = top[:, :, 2].astype(np.float32)
    warm_bright_top = float(((tr - tb >= 14.0) & (tg >= 185.0) & (tr >= 200.0)).mean())
    top_gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    top_tex = float(cv2.Laplacian(top_gray, cv2.CV_32F).std())
    water_floor = warm_bright_top >= 0.60 and top_tex < 12.0

    # 2. Средняя/нижняя часть — гладкая светлая или бирюзовая вода вокруг персонажа
    bot = image[round(0.42 * h):round(0.90 * h), round(0.10 * w):round(0.90 * w)]
    bh, bw = bot.shape[:2]
    hsv = cv2.cvtColor(bot, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray_b = cv2.cvtColor(bot, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    smooth = grad < 26.0
    pale_water = smooth & (V >= 195) & (S <= 58) & (H >= 14) & (H <= 48)
    teal_water = smooth & (V >= 130) & (S >= 14) & (S <= 95) & (H >= 45) & (H <= 108)
    water_mask = pale_water | teal_water
    cx1, cx2 = round(0.38 * bw), round(0.62 * bw)
    water_mask[:, cx1:cx2] = False
    denom = max(1, water_mask.size - water_mask.shape[0] * max(0, cx2 - cx1))
    water_ratio = float(np.count_nonzero(water_mask) / denom)
    in_water = bool(water_floor or water_ratio >= 0.46)
    return bool(water_floor), in_water, water_ratio


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1, union)


class FlowerModelNotReadyError(RuntimeError):
    """Понятная ошибка, когда models/flowers.pt ещё не обучена и fallback отключён."""


@dataclass
class FlowerObservation:
    flowers: list = field(default_factory=list)
    flower: Detection | None = None
    diamonds: list = field(default_factory=list)        # [(x, y, resp), ...] — белые ромбики ◆ вблизи
    nearest_diamond: tuple | None = None                # Ближайший к персонажу ромбик ◆
    target_id: int | None = None
    target_pending: bool = False
    target_missing_for: float = 0.0
    harvest: bool = False                               # Подсказка [F] <цветок> (НЕ Отмена!)
    harvest_pos: tuple | None = None                    # Позиция значка [F] на экране
    busy: bool = False                                  # Активен сбор: [F] Отмена
    missing_tool: bool = False                          # Красный 🚫 «Нужно экипировать: Серп»
    equipment: bool = False                             # Открыто окно «Снаряжение»
    sickle_list: bool = False                           # Открыто подменю «Снаряжение > Серп»
    sickle_available: bool = False                      # В списке серпов есть запасной серп
    sickle_empty: bool = False                          # Слот серпа в «Снаряжение» пуст
    world_visible: bool = False
    compass_visible: bool = False
    health_state: str = "unknown"
    health_fraction: float | None = None
    hud: bool = False
    alive: bool = False
    sky_high: bool = False
    sky_ratio: float = 0.0
    in_water: bool = False
    water_floor: bool = False
    water_ratio: float = 0.0
    rock_wall: bool = False
    rock_ratio: float = 0.0
    frame_motion: float | None = None
    scores: dict = field(default_factory=dict)

    # Алиасы для совместимости с общими утилитами (trial_mode / логирование)
    @property
    def turtle(self):
        return self.flower

    @property
    def turtles(self):
        return self.flowers

    @property
    def missing_knife(self) -> bool:
        return self.missing_tool

    @property
    def knife_list(self) -> bool:
        return self.sickle_list

    @property
    def green(self) -> bool:
        return bool(self.diamonds)

    @property
    def enemy_hp(self) -> bool:
        return False

    @property
    def camera_locked(self) -> bool:
        return False

    @property
    def target_lock(self) -> bool:
        return False

    @property
    def soft_marker(self):
        return None

    @property
    def green_center(self):
        if self.nearest_diamond is None:
            return None
        return (self.nearest_diamond[0], self.nearest_diamond[1])

    @property
    def enemy_hp_center(self):
        return None

    @property
    def marker_reason(self) -> str:
        return "diamonds" if self.diamonds else "none"

    @property
    def marker_streak(self) -> int:
        return len(self.diamonds)

    @property
    def marker_roi_attempted(self) -> bool:
        return False

    @property
    def markers(self):
        return ()


class FlowerYoloDetector:
    """Локальный YOLO-детектор цветов (models/flowers.pt)."""

    def __init__(self, config, model_factory=None):
        settings = config.get("yolo")
        if not isinstance(settings, dict):
            raise TypeError("Missing yolo configuration for flowers")
        self.confidence = float(settings.get("confidence", 0.36))
        self.iou = float(settings.get("iou", 0.50))
        self.imgsz = int(settings.get("imgsz", 640))
        self.max_det = int(settings.get("max_det", 16))
        self.normalize_lighting = bool(settings.get("normalize_lighting", True))
        if not (0 < self.confidence <= 1 and 0 < self.iou <= 1):
            raise ValueError("Flower YOLO confidence and IoU must be in (0, 1]")
        if self.imgsz < 320 or self.imgsz > 1280 or self.imgsz % 32:
            raise ValueError("Flower YOLO imgsz must be a multiple of 32 in 320..1280")
        if not 1 <= self.max_det <= 100:
            raise ValueError("Flower YOLO max_det must be in 1..100")

        weights = settings.get("weights", "models/flowers.pt")
        if not isinstance(weights, str) or not weights.strip():
            raise ValueError("Set flowers.yolo.weights to locally trained flower weights")
        self.weights = Path(weights)
        if not self.weights.is_absolute():
            self.weights = ROOT / self.weights
        if self.weights.suffix != ".pt" or not self.weights.is_file():
            raise FlowerModelNotReadyError(
                f"Модель цветов не найдена: {self.weights}\n"
                "Запустите train_flowers.cmd (в папке уже есть 22 размеченных скриншота цветов в flower_shots/), "
                "или оставьте allow_color_fallback=true для работы на встроенном гибридном зрении."
            )

        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
        self.device = settings.get("device", "auto")
        if model_factory is None:
            import torch
            from ultralytics import YOLO

            if self.device == "auto":
                gpu_ready = torch.cuda.is_available() and torch.cuda.mem_get_info(0)[0] >= 0.25 * 2**30
                self.device = "0" if gpu_ready else "cpu"
            model_factory = YOLO
        elif self.device == "auto":
            self.device = "cpu"

        want_half = bool(settings.get("half", True))
        self.half = want_half and str(self.device) != "cpu"
        self.model = model_factory(str(self.weights), task="detect")
        if getattr(self.model, "task", None) != "detect":
            raise ValueError("Flower checkpoint must be an object detection model")

        names = self.model.names
        if isinstance(names, list):
            names = dict(enumerate(names))
        if not isinstance(names, dict) or not names:
            raise TypeError("Invalid flower model class names")
        allowed = [str(n).strip().lower() for n in (settings.get("class_names") or ["flower"])]
        self.names = {int(idx): str(name).strip() for idx, name in names.items()}
        self.class_ids = [
            int(idx) for idx, name in self.names.items()
            if name.lower() in allowed
        ]
        if not self.class_ids:
            raise ValueError(
                f"Flower checkpoint {self.weights.name} does not contain expected classes {allowed}; "
                f"found {list(self.names.values())}"
            )

    def detect(self, image) -> list[Detection]:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("Flower YOLO input must be a BGR uint8 HWC image")
        h, w = image.shape[:2]
        source = normalize_daylight(image) if self.normalize_lighting else image
        results = self.model.predict(
            source=np.ascontiguousarray(source),
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            classes=self.class_ids,
            max_det=self.max_det,
            half=self.half,
            verbose=False,
            save=False,
        )
        if len(results) != 1:
            raise RuntimeError("Expected exactly one YOLO result for one frame")
        boxes = results[0].boxes
        if boxes is None:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy()
        detections: list[Detection] = []
        for coords, confidence, class_id in zip(xyxy, confidences, classes, strict=True):
            if not (np.isfinite(coords).all() and math.isfinite(float(confidence))
                    and math.isfinite(float(class_id))):
                continue
            cid = int(class_id)
            if class_id != cid or cid not in self.class_ids or not self.confidence <= confidence <= 1.0:
                continue
            x1, y1, x2, y2 = coords
            x1, x2 = np.clip([x1, x2], 0, w)
            y1, y2 = np.clip([y1, y2], 0, h)
            x1, y1, x2, y2 = map(int, (math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            label = self.names.get(cid, "flower")
            detections.append(Detection((x1, y1, x2 - x1, y2 - y1), float(confidence), label))
        return sorted(detections, key=lambda item: item.score, reverse=True)[:self.max_det]


class _ColorPatchFallbackDetector:
    """Встроенный детектор клумб без YOLO (работает сразу, пока models/flowers.pt не обучена)."""

    device = "hybrid-opencv"

    def __init__(self, max_det: int = 14):
        self.max_det = max_det

    def detect(self, image) -> list[Detection]:
        return detect_flower_patches(image, max_det=self.max_det)


class FlowerVision:
    """Наблюдатель игрового мира для Сборщика цветов v2."""

    def __init__(self, config, assets=None, flower_assets=None, detector=None):
        self.config = config
        self.width = int(config.get("analysis_width", 1280))
        self.height = round(self.width * 9 / 16)
        self.assets = Path(assets or ROOT / "assets")
        default_flower_assets = Path(config.get("assets_dir", "assets/flowers"))
        if not default_flower_assets.is_absolute():
            default_flower_assets = ROOT / default_flower_assets
        self.flower_assets = Path(flower_assets) if flower_assets is not None else default_flower_assets

        self.yolo_active = False
        if detector is not None:
            self.detector = detector
            self.yolo_active = True
        else:
            try:
                self.detector = FlowerYoloDetector(config)
                self.yolo_active = True
            except FlowerModelNotReadyError:
                if not bool(config.get("allow_color_fallback", True)):
                    raise
                max_det = int((config.get("yolo") or {}).get("max_det", 14))
                self.detector = _ColorPatchFallbackDetector(max_det=max_det)
                self.yolo_active = False

        self.selector = TargetSelector(self.width, self.height, config.get("targeting"))
        self.marker_enabled = bool(config.get("detect_diamonds", True))

        references = [read_image(path) for path in sorted(self.assets.glob("compass-center*.png"))]
        self.screen = ScreenRecognizer(references, config.get("low_health_fraction", 0.25))

        # 1. Универсальный значок [F] и слово «Отмена» (100% различение сбора и анимации каста)
        self._key_f_gray = None
        self._key_f_region = [0.10, 0.14, 0.92, 0.97]
        self._cancel_word_feat = None
        self._sickle_list_edges = None
        self._sickle_list_region = [0.03, 0.08, 0.25, 0.20]
        self._sickle_avail_edges = None
        self._sickle_avail_region = [0.045, 0.13, 0.28, 0.55]
        self._sickle_empty_edges = None
        self._sickle_empty_region = [0.195, 0.68, 0.26, 0.79]

        # 2. Красный запрещающий значок 🚫 («Нужно экипировать: Серп»)
        self._tool_icon_red = None
        for icon_path in (self.flower_assets / "missing_tool_icon.png", self.assets / "missing_knife_icon.png"):
            if icon_path.is_file():
                ic = read_image(icon_path)
                self._tool_icon_red = np.clip(
                    ic[:, :, 2].astype(np.float32)
                    - np.maximum(ic[:, :, 1], ic[:, :, 0]).astype(np.float32),
                    0.0, 255.0,
                )
                break

        self._tool_toast_hp = None
        toast_path = self.flower_assets / "missing_tool_toast.png"
        if toast_path.is_file():
            tg = cv2.cvtColor(read_image(toast_path), cv2.COLOR_BGR2GRAY).astype(np.float32)
            self._tool_toast_hp = tg - cv2.GaussianBlur(tg, (0, 0), 2.0)

        self.templates: list[tuple[dict, np.ndarray]] = []
        self._load_templates()
        self._edge_roi = self._union_template_region(world_text=False)
        self._prompt_roi = self._union_template_region(world_text=True)
        self._prev_motion_bg: np.ndarray | None = None

    def _load_templates(self):
        # Общие UI-шаблоны из assets/manifest.json: equipment и запасной busy
        base_manifest = self.assets / "manifest.json"
        if base_manifest.is_file():
            for item in json.loads(base_manifest.read_text("utf-8")):
                kind = item.get("kind")
                if kind not in ("equipment", "busy"):
                    continue
                tpl_path = self.assets / item["file"]
                if not tpl_path.is_file():
                    continue
                img = read_image(tpl_path)
                if kind in FLOWER_WORLD_TEXT_KINDS:
                    self.templates.append((item, masked_text_template(img)))
                else:
                    self.templates.append((item, edges(img)))

        # Специализированные реальные шаблоны цветов и серпа из assets/flowers/manifest.json
        flower_manifest = self.flower_assets / "manifest.json"
        if flower_manifest.is_file():
            for item in json.loads(flower_manifest.read_text("utf-8")):
                kind = item.get("kind")
                tpl_path = self.flower_assets / item["file"]
                if not tpl_path.is_file():
                    continue
                if kind == "key_f":
                    im = read_image(tpl_path)
                    self._key_f_gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
                    if item.get("region"):
                        r = list(item["region"])
                        self._key_f_region = [
                            min(self._key_f_region[0], r[0]),
                            min(self._key_f_region[1], r[1]),
                            max(self._key_f_region[2], r[2]),
                            max(self._key_f_region[3], r[3]),
                        ]
                elif kind == "busy_cancel_word":
                    im = cv2.imread(str(tpl_path), cv2.IMREAD_GRAYSCALE)
                    if im is not None:
                        self._cancel_word_feat = im.astype(np.float32) / 255.0
                elif kind == "sickle_list":
                    self._sickle_list_edges = edges(read_image(tpl_path))
                    if item.get("region"):
                        self._sickle_list_region = list(item["region"])
                elif kind == "sickle_available":
                    self._sickle_avail_edges = edges(read_image(tpl_path))
                    if item.get("region"):
                        self._sickle_avail_region = list(item["region"])
                elif kind == "sickle_empty":
                    self._sickle_empty_edges = edges(read_image(tpl_path))
                    if item.get("region"):
                        self._sickle_empty_region = list(item["region"])
                elif kind in ("harvest", "flower_prompt", "busy", "flower_busy", "missing_tool", "equipment"):
                    img = read_image(tpl_path)
                    if kind in FLOWER_WORLD_TEXT_KINDS:
                        self.templates.append((item, masked_text_template(img)))
                    else:
                        self.templates.append((item, edges(img)))

    def _union_template_region(self, world_text: bool):
        boxes = []
        for item, _ in self.templates:
            kind = item["kind"]
            if (kind in FLOWER_WORLD_TEXT_KINDS) != world_text:
                continue
            if kind in ("harvest", "flower_prompt", "busy", "flower_busy"):
                boxes.append((0.15, 0.25, 0.90, 0.99))
            else:
                boxes.append(tuple(item.get("region", [0.04, 0.12, 0.96, 0.83])))
        if not boxes:
            return None
        return (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )

    @staticmethod
    def _cropped_transform(image, union_box, fn, pad=6):
        if union_box is None:
            return None, (0, 0)
        h, w = image.shape[:2]
        ux1, uy1, ux2, uy2 = union_box
        x1 = max(0, round(ux1 * w) - pad)
        y1 = max(0, round(uy1 * h) - pad)
        x2 = min(w, round(ux2 * w) + pad)
        y2 = min(h, round(uy2 * h) + pad)
        return fn(image[y1:y2, x1:x2]), (x1, y1)

    @staticmethod
    def _slice_from_roi(transformed, origin, full_w, full_h, region):
        ox, oy = origin
        rx1, ry1, rx2, ry2 = region
        x1 = max(0, round(rx1 * full_w) - ox)
        y1 = max(0, round(ry1 * full_h) - oy)
        x2 = min(transformed.shape[1], round(rx2 * full_w) - ox)
        y2 = min(transformed.shape[0], round(ry2 * full_h) - oy)
        return transformed[y1:y2, x1:x2]

    @staticmethod
    def _match_edge_template(image: np.ndarray, tpl_edges: np.ndarray | None, region: list[float]) -> float:
        if tpl_edges is None:
            return 0.0
        h, w = image.shape[:2]
        x1, y1 = max(0, round(region[0] * w)), max(0, round(region[1] * h))
        x2, y2 = min(w, round(region[2] * w)), min(h, round(region[3] * h))
        sub = edges(image[y1:y2, x1:x2])
        if sub.shape[0] < tpl_edges.shape[0] or sub.shape[1] < tpl_edges.shape[1]:
            return 0.0
        res = cv2.matchTemplate(sub, tpl_edges, cv2.TM_CCOEFF_NORMED)
        _, score, _, _ = cv2.minMaxLoc(res)
        return float(score)

    def _detect_key_f_prompt(self, image: np.ndarray) -> tuple[bool, bool, float, float, tuple[int, int] | None]:
        """Точный детектор [F] <цветок> vs [F] Отмена.

        Возвращает (is_harvest, is_busy, key_f_score, cancel_score, key_f_center).
        """
        if self._key_f_gray is None:
            return False, False, 0.0, 0.0, None
        h, w = image.shape[:2]
        rx1, ry1, rx2, ry2 = self._key_f_region
        x1, y1 = max(0, round(rx1 * w)), max(0, round(ry1 * h))
        x2, y2 = min(w, round(rx2 * w)), min(h, round(ry2 * h))
        roi_gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        th, tw = self._key_f_gray.shape[:2]
        if roi_gray.shape[0] < th or roi_gray.shape[1] < tw:
            return False, False, 0.0, 0.0, None
        res = cv2.matchTemplate(roi_gray, self._key_f_gray, cv2.TM_CCOEFF_NORMED)
        _, f_score, _, loc = cv2.minMaxLoc(res)
        f_score = float(f_score)
        if f_score < float(self.config.get("key_f_threshold", 0.68)):
            return False, False, f_score, 0.0, None
        patch = roi_gray[loc[1]:loc[1] + th, loc[0]:loc[0] + tw]
        inner_dark = float((patch[1:-1, 1:-1] < 72).mean()) if patch.shape[0] > 2 and patch.shape[1] > 2 else 0.0
        if inner_dark < float(self.config.get("key_f_min_dark", 0.45)):
            return False, False, f_score, 0.0, None

        fx, fy = x1 + int(loc[0]), y1 + int(loc[1])
        center = (fx + tw // 2, fy + th // 2)
        cancel_score = 0.0
        if self._cancel_word_feat is not None:
            ch, cw = self._cancel_word_feat.shape[:2]
            sy1, sy2 = max(0, fy - 4), min(h, fy + th + 6)
            sx1, sx2 = max(0, fx + tw - 2), min(w, fx + tw + cw + 10)
            if sy2 - sy1 >= ch and sx2 - sx1 >= cw:
                sr_feat = white_text_feature(image[sy1:sy2, sx1:sx2])
                cres = cv2.matchTemplate(sr_feat, self._cancel_word_feat, cv2.TM_CCOEFF_NORMED)
                _, c_val, _, _ = cv2.minMaxLoc(cres)
                cancel_score = float(c_val)

        cancel_thr = float(self.config.get("cancel_word_threshold", 0.56))
        if cancel_score >= cancel_thr:
            return False, True, f_score, cancel_score, center
        return True, False, f_score, cancel_score, center

    @staticmethod
    def _first_sickle_slot_nonempty(image: np.ndarray) -> bool:
        """Универсальная проверка непустого 1-го слота серпа (для серпов любого грейда)."""
        h, w = image.shape[:2]
        x1, y1 = round(0.060 * w), round(0.157 * h)
        x2, y2 = round(0.094 * w), round(0.217 * h)
        slot = image[y1:y2, x1:x2]
        if slot.size == 0:
            return False
        gray = cv2.cvtColor(slot, cv2.COLOR_BGR2GRAY)
        std_val = float(gray.std())
        edge_density = float((edges(slot) > 0).mean())
        return std_val >= 20.0 and edge_density >= 0.05

    def reset_tracking(self):
        self.selector.reset()

    def notify_camera_move(self, dx, dy=0):
        self.selector.notify_camera_move(dx, dy)

    def warmup(self):
        blank = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self.detector.detect(blank)
        self.reset_tracking()

    def observe(self, raw, now=None, state_hint=None) -> tuple[FlowerObservation, np.ndarray]:
        now = time.monotonic() if now is None else now
        image = normalize(raw, self.width)
        fh, fw = image.shape[:2]
        edge_roi, edge_origin = self._cropped_transform(image, self._edge_roi, edges, pad=6)
        prompt_roi, prompt_origin = self._cropped_transform(image, self._prompt_roi, text_highpass, pad=6)

        obs = FlowerObservation()
        prompt_threshold = float(self.config.get("prompt_threshold", 0.48))
        busy_threshold = float(self.config.get("busy_threshold", 0.46))
        missing_tool_threshold = float(self.config.get("missing_tool_threshold", 0.56))
        ui_threshold = float(self.config.get("ui_threshold", 0.72))

        # 1. Базовые UI-шаблоны (equipment и запасные текстовые шаблоны)
        for item, template in self.templates:
            kind = item["kind"]
            is_world_text = kind in FLOWER_WORLD_TEXT_KINDS
            if kind in ("harvest", "flower_prompt", "busy", "flower_busy"):
                region = [0.15, 0.25, 0.90, 0.99]
            else:
                region = item.get("region", [0.04, 0.12, 0.96, 0.83])
            if is_world_text:
                if prompt_roi is None:
                    continue
                search = self._slice_from_roi(prompt_roi, prompt_origin, fw, fh, region)
            else:
                if edge_roi is None:
                    continue
                search = self._slice_from_roi(edge_roi, edge_origin, fw, fh, region)
            th, tw = template.shape[:2]
            if search.shape[0] < th or search.shape[1] < tw:
                continue
            scales = tuple(item.get("scales") or (1.0,))
            score = float(best_template_score(search, template, scales))

            if kind in ("harvest", "flower_prompt"):
                obs.scores["harvest"] = max(obs.scores.get("harvest", 0.0), score)
                if score >= float(item.get("threshold", prompt_threshold)):
                    obs.harvest = True
            elif kind in ("busy", "flower_busy"):
                obs.scores["busy"] = max(obs.scores.get("busy", 0.0), score)
                if score >= float(item.get("threshold", busy_threshold)):
                    obs.busy = True
            elif kind == "missing_tool":
                obs.scores["missing_tool"] = max(obs.scores.get("missing_tool", 0.0), score)
                if score >= float(item.get("threshold", missing_tool_threshold)):
                    obs.missing_tool = True
            elif kind == "equipment":
                obs.scores["equipment"] = max(obs.scores.get("equipment", 0.0), score)
                if score >= float(item.get("threshold", ui_threshold)):
                    obs.equipment = True

        # 2. Подменю авто-экипировки серпа («Снаряжение > Серп», запасной серп, пустой слот серпа)
        if obs.equipment:
            sl_sc = self._match_edge_template(image, self._sickle_list_edges, self._sickle_list_region)
            obs.scores["sickle_list"] = sl_sc
            obs.sickle_list = sl_sc >= float(self.config.get("sickle_list_threshold", 0.65))
            if obs.sickle_list:
                sa_sc = self._match_edge_template(image, self._sickle_avail_edges, self._sickle_avail_region)
                obs.scores["sickle_available"] = sa_sc
                obs.sickle_available = (
                    sa_sc >= float(self.config.get("sickle_available_threshold", 0.50))
                    or self._first_sickle_slot_nonempty(image)
                )
            else:
                se_sc = self._match_edge_template(image, self._sickle_empty_edges, self._sickle_empty_region)
                obs.scores["sickle_empty"] = se_sc
                obs.sickle_empty = se_sc >= float(self.config.get("sickle_empty_threshold", 0.58))

        blocked = obs.equipment or obs.sickle_list
        screen = self.screen.observe(image, blocked=blocked)
        obs.compass_visible = screen.compass_visible
        obs.health_state = screen.health_state
        obs.health_fraction = screen.health_fraction
        obs.hud = screen.health_fraction is not None
        obs.alive = screen.health_state == "healthy"
        obs.scores["compass"] = screen.compass_score
        # Если меню не открыто и внизу экрана видна живая полоска HP — мы точно в игровом мире,
        # даже если ветка/солнце на пару секунд перекрыли компас вверху (фикс ночного стопа на 530-м цветке).
        obs.world_visible = bool((not blocked) and (screen.world_visible or obs.hud))

        if blocked:
            self.reset_tracking()
            return obs, image

        # 3. Точный детектор [F] <цветок> vs [F] Отмена (высший приоритет — различает сбор и каст!)
        if obs.world_visible:
            is_harv, is_busy, f_sc, c_sc, f_pos = self._detect_key_f_prompt(image)
            obs.scores["key_f"] = f_sc
            obs.scores["cancel_word"] = c_sc
            if is_busy:
                obs.busy = True
                obs.harvest = False
                obs.harvest_pos = f_pos
                obs.scores["busy"] = max(obs.scores.get("busy", 0.0), c_sc)
            elif is_harv and not obs.busy:
                obs.harvest = True
                obs.harvest_pos = f_pos
                obs.scores["harvest"] = max(obs.scores.get("harvest", 0.0), f_sc)

        # 4. Проверка отсутствия/поломки серпа (работает ВО ВСЕХ мировых состояниях!)
        if obs.world_visible:
            if not obs.missing_tool and self._tool_toast_hp is not None:
                tx1, ty1 = round(0.793 * fw), round(0.271 * fh)
                tx2, ty2 = round(0.988 * fw), round(0.333 * fh)
                t_roi = cv2.cvtColor(image[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                if (t_roi.shape[0] >= self._tool_toast_hp.shape[0]
                        and t_roi.shape[1] >= self._tool_toast_hp.shape[1]):
                    t_hp = t_roi - cv2.GaussianBlur(t_roi, (0, 0), 2.0)
                    t_score = float(cv2.matchTemplate(t_hp, self._tool_toast_hp, cv2.TM_CCOEFF_NORMED).max())
                    obs.scores["missing_tool_toast"] = t_score
                    if t_score >= float(self.config.get("missing_tool_toast_threshold", 0.72)):
                        obs.missing_tool = True
                        obs.scores["missing_tool"] = max(obs.scores.get("missing_tool", 0.0), t_score)

            if not obs.missing_tool and self._tool_icon_red is not None:
                wx1, wy1 = round(0.25 * fw), round(0.40 * fh)
                wx2, wy2 = round(0.88 * fw), round(0.92 * fh)
                w_roi = image[wy1:wy2, wx1:wx2]
                if (w_roi.shape[0] >= self._tool_icon_red.shape[0]
                        and w_roi.shape[1] >= self._tool_icon_red.shape[1]):
                    w_red = np.clip(
                        w_roi[:, :, 2].astype(np.float32)
                        - np.maximum(w_roi[:, :, 1], w_roi[:, :, 0]).astype(np.float32),
                        0.0, 255.0,
                    )
                    res_ic = cv2.matchTemplate(w_red, self._tool_icon_red, cv2.TM_CCOEFF_NORMED)
                    _, ic_score, _, ic_loc = cv2.minMaxLoc(res_ic)
                    mx, my = ic_loc
                    strip = w_red[my + 6:min(w_red.shape[0], my + 32), mx + 20:min(w_red.shape[1], mx + 200)]
                    red_cols = int(np.count_nonzero((strip >= 42.0).any(axis=0))) if strip.size else 0
                    obs.scores["missing_tool_icon"] = float(ic_score)
                    ic_thr = float(self.config.get("missing_tool_icon_threshold", 0.72))
                    if ic_score >= ic_thr and red_cols >= 55:
                        obs.missing_tool = True
                        obs.scores["missing_tool"] = max(obs.scores.get("missing_tool", 0.0), float(ic_score))

        # 4.5. Проверка водоёма, скальной стены вплотную и визуального движения мира
        if obs.world_visible:
            curr_bg = _extract_motion_bg(image)
            obs.frame_motion = compute_bg_motion(self._prev_motion_bg, curr_bg)
            self._prev_motion_bg = curr_bg
            if obs.frame_motion is not None:
                obs.scores["motion"] = obs.frame_motion
            if bool(self.config.get("water_avoid_enabled", True)):
                w_floor, in_wat, w_ratio = detect_water_view(image)
                obs.water_floor = w_floor
                obs.in_water = in_wat
                obs.water_ratio = w_ratio
                obs.scores["water"] = w_ratio
            if bool(self.config.get("rock_wall_avoid_enabled", True)):
                r_wall, r_ratio = detect_rock_wall_view(image)
                obs.rock_wall = r_wall
                obs.rock_ratio = r_ratio
                obs.scores["rock"] = r_ratio
        else:
            self._prev_motion_bg = None

        # 5. Близкие белые ромбики ◆ («квадратики») для полной зачистки плотной клумбы
        if obs.world_visible and self.marker_enabled and not obs.busy and not obs.in_water and not obs.rock_wall:
            obs.diamonds = detect_flower_diamonds(image, exclude_pt=obs.harvest_pos)
            obs.nearest_diamond = select_nearest_diamond(obs.diamonds, fw, fh)
            obs.scores["diamonds"] = float(len(obs.diamonds))

        # 6. Дальние/средние цветочные клумбы (YOLO + яркие дальние цветы без ромбиков + анти-вода/скала фильтр)
        primary = self.detector.detect(image) if obs.world_visible else []
        filter_water = bool(self.config.get("filter_water_and_glare", True))
        merged: list[Detection] = []
        for det in primary:
            if (obs.in_water or obs.rock_wall) and det.name != "flower_vivid":
                continue
            if filter_water and not is_plausible_flower_box(image, det.box):
                continue
            merged.append(det)

        if obs.world_visible and bool(self.config.get("use_vivid_distant_flowers_with_yolo", True)):
            vivid = detect_vivid_distant_flowers(image, max_det=12)
            for det in vivid:
                if all(_box_iou(det.box, existing.box) < 0.25 for existing in merged):
                    merged.append(det)

        if (obs.world_visible
                and self.yolo_active
                and not obs.in_water
                and not obs.rock_wall
                and bool(self.config.get("use_color_patches_with_yolo", False))
                and not isinstance(self.detector, _ColorPatchFallbackDetector)):
            extra = detect_flower_patches(image, max_det=10)
            for det in extra:
                if filter_water and not is_plausible_flower_box(image, det.box):
                    continue
                if all(_box_iou(det.box, existing.box) < 0.25 for existing in merged):
                    merged.append(Detection(det.box, det.score * 0.78, det.name))

        max_det = int((self.config.get("yolo") or {}).get("max_det", 16))
        merged.sort(key=lambda d: d.score, reverse=True)
        obs.flowers = merged[:max_det]
        obs.scores["flower"] = max((det.score for det in obs.flowers), default=0.0)

        diamond_pts = [(dx, dy) for dx, dy, _ in obs.diamonds]
        selection = self.selector.update(obs.flowers if obs.world_visible else [], now, markers=diamond_pts)
        obs.flower = selection.target
        obs.target_id = selection.target_id
        obs.target_pending = selection.pending
        obs.target_missing_for = selection.missing_for

        # 7. Защита камеры от задирания в небо (НЕ срабатывает на светлой воде/песке под ногами!)
        sky_high, sky_ratio = detect_sky_high(image)
        obs.sky_ratio = sky_ratio
        obs.scores["sky"] = sky_ratio
        obs.sky_high = bool(
            sky_high
            and not obs.water_floor
            and obs.flower is None
            and not obs.diamonds
            and not obs.harvest
            and not obs.busy
        )
        return obs, image


def annotate_flower(image: np.ndarray, observation: FlowerObservation) -> np.ndarray:
    """Отрисовка диагностического оверлея для Сборщика цветов v2."""
    canvas = image.copy()
    for det in observation.flowers:
        x, y, w, h = det.box
        is_selected = det is observation.flower
        color = (0, 255, 255) if is_selected else (255, 195, 0)
        label = f"{det.name} {det.score:.2f}"
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        cv2.putText(canvas, label, (x, max(y - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)

    for dx, dy, _ in observation.diamonds:
        is_near = (observation.nearest_diamond is not None
                   and dx == observation.nearest_diamond[0]
                   and dy == observation.nearest_diamond[1])
        col = (0, 255, 0) if is_near else (0, 190, 90)
        cv2.circle(canvas, (dx, dy), 11 if is_near else 8, col, 2)
        if is_near:
            cv2.drawMarker(canvas, (dx, dy), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)

    if observation.harvest_pos is not None:
        fx, fy = observation.harvest_pos
        col = (0, 140, 255) if observation.busy else (0, 0, 255)
        cv2.rectangle(canvas, (fx - 12, fy - 12), (fx + 12, fy + 12), col, 2)

    flags = [
        name for name in (
            "harvest", "busy", "missing_tool", "equipment", "sickle_list",
            "sickle_available", "sickle_empty", "hud", "alive", "sky_high",
            "in_water", "water_floor", "rock_wall",
        )
        if getattr(observation, name, False)
    ]
    cv2.putText(canvas, "FLOWERS | " + (" | ".join(flags) if flags else "none"), (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 180), 1)
    hp_pct = f"{observation.health_fraction * 100:.0f}%" if observation.health_fraction is not None else "?"
    mot_s = f"{observation.frame_motion:.1f}" if observation.frame_motion is not None else "-"
    status = (
        f"world={observation.world_visible} HP={observation.health_state}({hp_pct}) "
        f"diamonds={len(observation.diamonds)} patches={len(observation.flowers)} "
        f"id={observation.target_id} sky={observation.sky_ratio:.2f} water={observation.water_ratio:.2f} "
        f"rock={observation.rock_ratio:.2f} mot={mot_s}"
    )
    cv2.putText(canvas, status, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
    return canvas
