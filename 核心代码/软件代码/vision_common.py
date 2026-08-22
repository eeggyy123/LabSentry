from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from car_vision.junction_roi import (
    REGION_NAMES,
    ActivationConfig,
    JunctionResult,
    ROISet,
    analyze_junction,
)

@dataclass
class ProcessingConfig:
    """视觉后处理参数。

    这组参数服务于两件事：
    1. 从道路分割 mask 中提取稳定中心线
    2. 基于 mask 几何形状给出一个初版 path_type

    后续如果你要把 path_type 改成 CNN，只需要保留中心线相关参数，
    然后替换 classify_path_type() 的实现即可。
    """

    threshold: int = 127
    close_kernel: int = 5
    open_kernel: int = 3
    min_component_area: int = 500
    keep_only_bottom_component: bool = True
    bottom_touch_margin: int = 4
    roi_top_ratio: float = 0.25
    row_step: int = 3
    max_dx_per_step: int = 120
    smooth_penalty: float = 0.06
    smooth_window: int = 11
    min_points: int = 12
    lookahead_ratio: float = 0.65
    min_bottom_width_px: int = 20
    junction_band_top_ratio: float = 0.35
    junction_band_bottom_ratio: float = 0.60
    min_branch_width_px: int = 25
    min_junction_rows: int = 4
    low_confidence_points: int = 16


@dataclass
class PerceptionResult:
    """发布给 robot.py 的核心结果。

    path_type 当前可能取值：
    - straight
    - cross
    - t_bottom / t_right / t_left
    - l_left / l_right
    - blocked / unknown
    """

    angle_error: float
    path_type: str
    confidence: float
    center_x: float
    image_width: int
    centerline_points: int
    mask_area: int
    stamp: float


@dataclass
class AnalysisArtifacts:
    """一次 mask 分析的中间结果集合。

    这样做的好处是：
    - 在线 ROS 节点可直接拿 result 去发布 perception_result
    - 调试脚本还能拿 binary / centerline / target_point 去可视化
    """

    binary: np.ndarray
    centerline: np.ndarray
    target_point: Optional[tuple[int, int]]
    result: PerceptionResult
    junction_result: Optional[JunctionResult] = None


def ensure_odd(value: int, minimum: int = 3) -> int:
    """保证形态学核或平滑窗口是奇数。"""
    v = max(minimum, int(value))
    if v % 2 == 0:
        v += 1
    return v


def keep_best_component(binary: np.ndarray, cfg: ProcessingConfig) -> np.ndarray:
    """保留最像道路的主连通域。

    核心偏好：
    - 面积大
    - 靠近图像中心
    - 最好接触图像底边

    这样可以在分割图较乱时，把上方孤立噪声和边缘小块尽量抑制掉。
    """
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num <= 1:
        return np.zeros_like(binary)

    h, w = binary.shape
    best_idx = -1
    best_score = -1.0

    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < cfg.min_component_area:
            continue

        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        touches_bottom = (y + bh) >= (h - cfg.bottom_touch_margin)
        if cfg.keep_only_bottom_component and not touches_bottom:
            continue

        center_x = x + bw / 2.0
        center_bonus = 1.0 - abs(center_x - (w / 2.0)) / max(1.0, (w / 2.0))
        center_bonus = max(0.0, center_bonus)
        score = float(area) + center_bonus * 5000.0 + (2000.0 if touches_bottom else 0.0) # 打分规则：面积为主，靠中心和接触底边有额外加分
        if score > best_score:
            best_score = score
            best_idx = i

    if best_idx < 0:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if int(stats[largest, cv2.CC_STAT_AREA]) < cfg.min_component_area:
            return np.zeros_like(binary)
        best_idx = largest

    out = np.zeros_like(binary)
    out[labels == best_idx] = 255
    return out


def fill_holes(binary: np.ndarray) -> np.ndarray:
    """填充主道路区域内部孔洞。"""
    if cv2.countNonZero(binary) == 0:
        return binary
    h, w = binary.shape
    flood = binary.copy()
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, mask, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    return cv2.bitwise_or(binary, flood_inv)


def preprocess_mask(mask_gray: np.ndarray, cfg: ProcessingConfig) -> np.ndarray:
    """对分割 mask 做稳健化预处理。

    流水线：
    - 二值化
    - 闭运算填裂缝
    - 开运算去小毛刺
    - 保留主道路连通域
    - 填孔
    """
    _, binary = cv2.threshold(mask_gray, cfg.threshold, 255, cv2.THRESH_BINARY)

    ck = ensure_odd(cfg.close_kernel, 3)
    ok = ensure_odd(cfg.open_kernel, 3)
    c_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck))
    o_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ok, ok))

    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, c_kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, o_kernel, iterations=1)
    binary = keep_best_component(binary, cfg)
    binary = fill_holes(binary)
    return binary


def smooth_1d(values: np.ndarray, window: int) -> np.ndarray:
    """对中心线 x 序列做简单移动平均平滑。"""
    if len(values) < 3:
        return values
    w = ensure_odd(window, 3)
    if len(values) < w:
        return values
    pad = w // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones((w,), dtype=np.float32) / float(w)
    return np.convolve(padded, kernel, mode="valid")


def extract_centerline_from_mask(binary: np.ndarray, cfg: ProcessingConfig) -> np.ndarray:
    """从道路区域中提取中心线。

    方法仍沿用你现有示例里的核心思路：
    - 先做距离变换，让“越靠中心的位置分数越高”
    - 再从底向上逐行找点，同时惩罚与上一行 x 的大跳变

    这样即使 mask 有噪声，也通常比直接取轮廓中心更稳。
    """
    h, w = binary.shape
    if cv2.countNonZero(binary) == 0:
        return np.empty((0, 2), dtype=np.int32)

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    y_top = int(max(0, min(h - 1, round(h * cfg.roi_top_ratio))))
    ys = list(range(h - 1, y_top - 1, -max(1, cfg.row_step)))

    points: list[tuple[float, int]] = []
    prev_x: float | None = None

    for y in ys:
        xs = np.where(binary[y] > 0)[0]
        if xs.size < 2:
            continue

        if prev_x is None:
            x_scores = dist[y, xs]
            x = float(xs[int(np.argmax(x_scores))])
            points.append((x, y))
            prev_x = x
            continue

        dx = np.abs(xs.astype(np.float32) - prev_x)
        local = np.where(dx <= cfg.max_dx_per_step)[0]
        cand = xs[local] if local.size > 0 else xs
        score = dist[y, cand] - cfg.smooth_penalty * np.abs(cand.astype(np.float32) - prev_x)
        best = float(cand[int(np.argmax(score))])
        points.append((best, y))
        prev_x = best

    if len(points) < cfg.min_points:
        return np.empty((0, 2), dtype=np.int32)

    xs = np.array([p[0] for p in points], dtype=np.float32)
    ys_arr = np.array([p[1] for p in points], dtype=np.int32)
    xs = smooth_1d(xs, cfg.smooth_window)
    xs = np.clip(xs, 0, w - 1)
    return np.stack([xs.astype(np.int32), ys_arr], axis=1)


def polyline_length(points: np.ndarray) -> float:
    """计算中心线折线长度，主要用于调试和质量评估。"""
    if len(points) < 2:
        return 0.0
    dif = np.diff(points.astype(np.float32), axis=0)
    seg = np.hypot(dif[:, 0], dif[:, 1])
    return float(np.sum(seg))


def resample_polyline(points: np.ndarray, n: int) -> np.ndarray:
    """按弧长重采样中心线，保留作调试/后续扩展使用。"""
    if len(points) == 0:
        return np.empty((0, 2), dtype=np.float32)
    if len(points) == 1:
        p = points[0].astype(np.float32)
        return np.repeat(p.reshape(1, 2), max(1, n), axis=0)

    p = points.astype(np.float32)
    dif = np.diff(p, axis=0)
    seg = np.hypot(dif[:, 0], dif[:, 1])
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(s[-1])
    if total < 1e-6:
        return np.repeat(p[:1], max(1, n), axis=0)

    t = np.linspace(0.0, total, max(2, n), dtype=np.float32)
    x = np.interp(t, s, p[:, 0])
    y = np.interp(t, s, p[:, 1])
    return np.stack([x, y], axis=1)


def compute_target_point(centerline: np.ndarray, image_height: int, lookahead_ratio: float) -> Optional[tuple[int, int]]:
    """在中心线上选一个前瞻目标点。

    TODO: 可以改进成区间内区几个点进行加权平均

    不直接用最底部点，是为了减少近场抖动带来的控制震荡。
    """
    if len(centerline) == 0:
        return None

    target_y = int(round(image_height * lookahead_ratio))
    idx = int(np.argmin(np.abs(centerline[:, 1] - target_y)))
    pt = centerline[idx]
    return int(pt[0]), int(pt[1])


def compute_angle_error(target_point: Optional[tuple[int, int]], image_width: int, image_height: int) -> float:
    """根据目标点生成带符号的偏差角。

    这里输出的是“控制更友好”的角误差，而不是直接发像素差。
    后续 robot.py 直接用它做比例控制即可。
    """
    if target_point is None:
        return 0.0
    image_center_x = image_width / 2.0
    target_x, target_y = target_point
    dx = image_center_x - float(target_x)
    lookahead_dy = max(1.0, float(image_height - target_y))
    return float(math.atan2(dx, lookahead_dy))


def estimate_bottom_width(binary: np.ndarray, rows: int = 8) -> float:
    """估计图像底部若干行中的平均道路宽度。"""
    h, _ = binary.shape
    start = max(0, h - rows)
    widths: list[int] = []
    for y in range(start, h):
        xs = np.where(binary[y] > 0)[0]
        if xs.size > 1:
            widths.append(int(xs[-1] - xs[0] + 1))
    if not widths:
        return 0.0
    return float(np.mean(widths))


def junction_confidence(junction_result: JunctionResult) -> float:
    """把 ROI 激活结果粗略映射成一个 0~1 的分类置信度。"""
    if junction_result.junction_type == "blocked":
        return 0.0

    active_names = [name for name in REGION_NAMES if junction_result.active.get(name, False)]
    if not active_names:
        return 0.0

    ratios = [junction_result.ratios[name] for name in active_names]
    base = float(np.mean(ratios)) if ratios else 0.0
    if junction_result.junction_type == "straight":
        return float(np.clip(max(0.75, base), 0.0, 0.98))
    return float(np.clip(max(0.82, base), 0.0, 0.99))


def classify_path_type(
    binary: np.ndarray,
    centerline: np.ndarray,
    cfg: ProcessingConfig,
    junction_result: Optional[JunctionResult] = None,
) -> tuple[str, float]:
    """给出道路类型的初版规则实现。
    TODO: CNN?
    这是后续最方便替换成 CNN 的函数边界。

    当前规则版逻辑：
    1. 先判断 blocked：主区域太小 / 中心线失败 / 底部宽度过窄
    2. 如果提供了 junction_result，则按 ROI 真值表输出详细路口类型
    3. 点数偏少但未彻底失败 -> unknown / 低置信 straight
    4. 其它情况 -> straight
    """
    mask_area = int(cv2.countNonZero(binary))
    # TODO: 这里的 blocked 判定后续改成更可靠的专用规则，
    # 不要只依赖面积、中心线点数和底部宽度这三个粗特征。
    if mask_area < cfg.min_component_area:
        return "blocked", 0.0

    if len(centerline) < cfg.min_points:
        return "blocked", 0.0

    bottom_width = estimate_bottom_width(binary)
    if bottom_width < cfg.min_bottom_width_px:
        return "blocked", 0.0

    if junction_result is not None:
        path_type = junction_result.junction_type
        confidence = junction_confidence(junction_result)
        if path_type == "straight" and len(centerline) < cfg.low_confidence_points:
            return "straight", min(confidence, 0.7)
        return path_type, confidence

    if len(centerline) < cfg.low_confidence_points:
        return "unknown", 0.5

    return "straight", 0.95


def build_perception_payload(
    *,
    angle_error: float,
    path_type: str,
    confidence: float,
    center_x: float,
    image_width: int,
    centerline_points: int,
    mask_area: int,
    stamp: float,
) -> dict:
    """构造发布给 robot.py 的 JSON 载荷。"""
    return {
        "angle_error": float(angle_error),
        "path_type": str(path_type),
        "confidence": float(confidence),
        "center_x": float(center_x),
        "image_width": int(image_width),
        "centerline_points": int(centerline_points),
        "mask_area": int(mask_area),
        "stamp": float(stamp),
    }


def analyze_mask(
    mask_gray: np.ndarray,
    cfg: ProcessingConfig,
    stamp: float,
    roi_set: Optional[ROISet] = None,
    junction_cfg: Optional[ActivationConfig] = None,
    prev_active: Optional[dict[str, bool]] = None,
) -> AnalysisArtifacts:
    """对一张道路 mask 做完整分析。

    顺序是：
    1. 预处理 mask
    2. 提中心线
    3. 取前瞻目标点
    4. 计算 angle_error
    5. 如有 ROI，则先按 junction_roi 真值表做路口判定
    6. 分类 path_type

    path_type 现支持：
    - straight
    - cross
    - t_bottom / t_right / t_left
    - l_left / l_right
    - blocked
    - unknown
    """
    binary = preprocess_mask(mask_gray, cfg)
    centerline = extract_centerline_from_mask(binary, cfg)
    target_point = compute_target_point(centerline, binary.shape[0], cfg.lookahead_ratio)
    angle_error = compute_angle_error(target_point, binary.shape[1], binary.shape[0])
    junction_result = None
    if roi_set is not None:
        junction_result = analyze_junction(
            binary,
            roi_set,
            junction_cfg if junction_cfg is not None else ActivationConfig(),
            prev_active,
        )

    path_type, confidence = classify_path_type(binary, centerline, cfg, junction_result)
    center_x = float(target_point[0]) if target_point is not None else float(binary.shape[1] / 2.0)
    payload = build_perception_payload(
        angle_error=angle_error,
        path_type=path_type,
        confidence=confidence,
        center_x=center_x,
        image_width=binary.shape[1],
        centerline_points=len(centerline),
        mask_area=int(cv2.countNonZero(binary)),
        stamp=stamp,
    )
    result = PerceptionResult(**payload)
    return AnalysisArtifacts(
        binary=binary,
        centerline=centerline,
        target_point=target_point,
        result=result,
        junction_result=junction_result,
    )


def draw_overlay(
    image: np.ndarray,
    binary: np.ndarray,
    centerline: np.ndarray,
    target_point: Optional[tuple[int, int]] = None,
    path_type: Optional[str] = None,
) -> np.ndarray:
    """在原图上叠加道路区域、中心线和目标点。"""
    vis = image.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    overlay = np.zeros_like(vis)
    overlay[:, :, 1] = binary
    vis = cv2.addWeighted(vis, 1.0, overlay, 0.30, 0.0)

    h, w = binary.shape
    cam_x = w // 2
    cv2.line(vis, (cam_x, 0), (cam_x, h - 1), (0, 255, 255), 2, cv2.LINE_AA)

    if centerline.size > 1:
        pts = centerline.reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], False, (0, 0, 255), 3, cv2.LINE_AA)

    if target_point is not None:
        cv2.circle(vis, target_point, 6, (255, 80, 0), -1, cv2.LINE_AA)

    if path_type:
        cv2.putText(vis, path_type, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def draw_mask_centerline(binary: np.ndarray, centerline: np.ndarray, target_point: Optional[tuple[int, int]] = None) -> np.ndarray:
    """在二值图上画中心线与目标点。"""
    vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    if centerline.size > 1:
        cv2.polylines(vis, [centerline.reshape(-1, 1, 2)], False, (0, 0, 255), 2, cv2.LINE_AA)
    if target_point is not None:
        cv2.circle(vis, target_point, 5, (255, 80, 0), -1, cv2.LINE_AA)
    return vis
