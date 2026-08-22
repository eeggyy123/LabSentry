"""路口特征区域(ROI)分析 module。

纯函数实现，不依赖 rclpy，可被标定程序、显示节点、path_perception 共用。

职责：
1. 读取标定 YAML(三个特征框的相对/绝对 xyxy)
2. 按目标图实际尺寸把相对框还原成像素框
3. 分析黑白掩码图中各特征框的白色占比，判断是否“激活”
4. 按映射表把(front, left, right)激活组合分类成路口类型 + 可走方向

设计要点：
- 运行时优先用相对(rel)区域，按目标图尺寸还原，换分辨率不用重标。
- 激活判断支持双阈值滞回(进入/退出)，抗噪。需要调用方维护上一次状态。
- 分类严格按 req.md 的真值表，并补上(0,0,0)->blocked 这一行。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import yaml


# 特征区域的固定名字，顺序即真值表里的 (front, left, right)
REGION_NAMES = ("front", "left", "right")

# xyxy 区域：(x1, y1, x2, y2)
BoxAbs = Tuple[int, int, int, int]
BoxRel = Tuple[float, float, float, float]


@dataclass
class ROISet:
    """一次标定的结果。

    calib_size: 标定时所用图像尺寸 (width, height)
    abs_boxes:  绝对像素 xyxy，键为 REGION_NAMES
    rel_boxes:  相对 xyxy(0~1)，键为 REGION_NAMES
    """

    calib_size: Tuple[int, int]
    abs_boxes: Dict[str, BoxAbs]
    rel_boxes: Dict[str, BoxRel]


@dataclass
class ActivationConfig:
    """激活判断参数。

    enter_ratio / exit_ratio 构成双阈值滞回：
    - 当前未激活时，白占比 >= enter_ratio 才翻成激活
    - 当前已激活时，白占比 <  exit_ratio 才翻成熄灭
    令 exit_ratio == enter_ratio 即退化为单阈值(无滞回)。

    threshold_value: 灰度二值化阈值，>该值视为白(前景)。
    """

    enter_ratio: float = 0.6
    exit_ratio: float = 0.4
    threshold_value: int = 127


# ----------------------------------------------------------------------------
# YAML 读写
# ----------------------------------------------------------------------------
def save_roi_yaml(path: str, roi_set: ROISet) -> None:
    """把标定结果写成 YAML。"""
    data = {
        "calib_image_size": {
            "width": int(roi_set.calib_size[0]),
            "height": int(roi_set.calib_size[1]),
        },
        "regions": {
            name: {
                "abs": [int(v) for v in roi_set.abs_boxes[name]],
                "rel": [float(v) for v in roi_set.rel_boxes[name]],
            }
            for name in REGION_NAMES
            if name in roi_set.abs_boxes and name in roi_set.rel_boxes
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def load_roi_yaml(path: str) -> ROISet:
    """读取标定 YAML，构造 ROISet。"""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    size = data["calib_image_size"]
    calib_size = (int(size["width"]), int(size["height"]))

    abs_boxes: Dict[str, BoxAbs] = {}
    rel_boxes: Dict[str, BoxRel] = {}
    regions = data.get("regions", {})
    for name in REGION_NAMES:
        if name not in regions:
            raise ValueError(f"ROI yaml 缺少特征区域: {name}")
        region = regions[name]
        abs_boxes[name] = tuple(int(v) for v in region["abs"])  # type: ignore[assignment]
        rel_boxes[name] = tuple(float(v) for v in region["rel"])  # type: ignore[assignment]

    return ROISet(calib_size=calib_size, abs_boxes=abs_boxes, rel_boxes=rel_boxes)


# ----------------------------------------------------------------------------
# 几何：相对框 -> 目标图像素框
# ----------------------------------------------------------------------------
def rel_to_abs(box_rel: BoxRel, img_w: int, img_h: int) -> BoxAbs:
    """把相对 xyxy(0~1) 按目标图尺寸还原成像素 xyxy，并裁剪到图像范围内。"""
    x1 = int(round(box_rel[0] * img_w))
    y1 = int(round(box_rel[1] * img_h))
    x2 = int(round(box_rel[2] * img_w))
    y2 = int(round(box_rel[3] * img_h))
    # 归一化顺序，保证 x1<x2, y1<y2
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    # 裁剪到图像内，且保证至少 1px 宽高
    x1 = max(0, min(img_w - 1, x1))
    y1 = max(0, min(img_h - 1, y1))
    x2 = max(x1 + 1, min(img_w, x2))
    y2 = max(y1 + 1, min(img_h, y2))
    return (x1, y1, x2, y2)


def abs_to_rel(box_abs: BoxAbs, img_w: int, img_h: int) -> BoxRel:
    """把像素 xyxy 转成相对 xyxy(0~1)。供标定程序保存时用。"""
    w = max(1, img_w)
    h = max(1, img_h)
    return (
        box_abs[0] / w,
        box_abs[1] / h,
        box_abs[2] / w,
        box_abs[3] / h,
    )


def resolve_regions(roi_set: ROISet, img_w: int, img_h: int) -> Dict[str, BoxAbs]:
    """按目标图实际尺寸还原三个特征框(优先用相对区域)。"""
    return {name: rel_to_abs(roi_set.rel_boxes[name], img_w, img_h) for name in REGION_NAMES}


# ----------------------------------------------------------------------------
# 激活判断
# ----------------------------------------------------------------------------
def region_white_ratio(binary: np.ndarray, box: BoxAbs) -> float:
    """计算特征框内白色像素(>0)占比，范围 0~1。"""
    x1, y1, x2, y2 = box
    roi = binary[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    return float(np.count_nonzero(roi)) / float(roi.size)


def apply_hysteresis(ratio: float, prev_active: bool, cfg: ActivationConfig) -> bool:
    """对单个特征框应用双阈值滞回，返回新的激活状态。"""
    if prev_active:
        # 已激活：低于退出阈值才熄灭
        return ratio >= cfg.exit_ratio
    # 未激活：达到进入阈值才点亮
    return ratio >= cfg.enter_ratio


@dataclass
class RegionAnalysis:
    """三个特征框的分析结果。"""

    active: Dict[str, bool]
    ratios: Dict[str, float]
    boxes: Dict[str, BoxAbs]


def analyze_regions(
    binary: np.ndarray,
    regions: Dict[str, BoxAbs],
    cfg: ActivationConfig,
    prev_active: Optional[Dict[str, bool]] = None,
) -> RegionAnalysis:
    """分析掩码图中三个特征框的白占比与激活状态。

    Args:
        binary: 黑白掩码(白>0 为道路)
        regions: 像素 xyxy 框，来自 resolve_regions()
        cfg: 激活参数(双阈值滞回)
        prev_active: 上一帧的激活状态；None 时按全部未激活处理(冷启动)

    Returns:
        RegionAnalysis(active, ratios, boxes)
    """
    if prev_active is None:
        prev_active = {name: False for name in REGION_NAMES}

    ratios: Dict[str, float] = {}
    active: Dict[str, bool] = {}
    for name in REGION_NAMES:
        ratio = region_white_ratio(binary, regions[name])
        ratios[name] = ratio
        active[name] = apply_hysteresis(ratio, prev_active.get(name, False), cfg)

    return RegionAnalysis(active=active, ratios=ratios, boxes=dict(regions))


# ----------------------------------------------------------------------------
# 真值表分类
# ----------------------------------------------------------------------------
# (front, left, right) -> (junction_type, available_dirs)
# available_dirs 为车体相对方向：F 直行 / L 左转 / R 右转，对接 robot.py 的相对转向。
_TRUTH_TABLE: Dict[Tuple[bool, bool, bool], Tuple[str, Tuple[str, ...]]] = {
    (True, False, False): ("straight", ("F",)),          # 直道(非路口)
    (True, True, True): ("cross", ("F", "L", "R")),      # 十字路口
    (False, True, True): ("t_bottom", ("L", "R")),       # T-从下进入
    (True, True, False): ("t_right", ("F", "L")),        # T-从右边进入
    (True, False, True): ("t_left", ("F", "R")),         # T-从左边进入
    (False, True, False): ("l_left", ("L",)),            # L-左转
    (False, False, True): ("l_right", ("R",)),           # L-右转
    (False, False, False): ("blocked", ()),              # 补充：全灭=前方死路/丢线
}


def classify_junction(front: bool, left: bool, right: bool) -> Tuple[str, Tuple[str, ...]]:
    """按真值表把激活组合分类成 (junction_type, available_dirs)。"""
    return _TRUTH_TABLE[(bool(front), bool(left), bool(right))]


@dataclass
class JunctionResult:
    """对外的完整路口分析结果。"""

    junction_type: str
    available_dirs: Tuple[str, ...]
    active: Dict[str, bool]
    ratios: Dict[str, float]
    boxes: Dict[str, BoxAbs] = field(default_factory=dict)


def analyze_junction(
    binary: np.ndarray,
    roi_set: ROISet,
    cfg: ActivationConfig,
    prev_active: Optional[Dict[str, bool]] = None,
) -> JunctionResult:
    """一站式：还原框 -> 激活分析 -> 真值表分类。

    这是节点/path_perception 最常调用的入口。
    binary 可为任意尺寸，内部按其尺寸还原相对框。
    """
    h, w = binary.shape[:2]
    regions = resolve_regions(roi_set, w, h)
    analysis = analyze_regions(binary, regions, cfg, prev_active)
    jtype, dirs = classify_junction(
        analysis.active["front"], analysis.active["left"], analysis.active["right"]
    )
    return JunctionResult(
        junction_type=jtype,
        available_dirs=dirs,
        active=analysis.active,
        ratios=analysis.ratios,
        boxes=analysis.boxes,
    )
