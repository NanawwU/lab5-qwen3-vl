# -*- coding: utf-8 -*-
"""视觉工具集：裁剪放大、网格定位、图像增强

坐标统一使用 0~1000 归一化整数，避免模型换算像素出错。
三个工具都无副作用（不修改传入图像）、结果确定、失败时抛出可读异常。
"""

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter


def _to_px(bbox, w, h):
    """归一化 bbox [x1, y1, x2, y2] -> 像素坐标，并做越界与最小尺寸保护"""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox 必须是长度为 4 的数组 [x1, y1, x2, y2]")
    try:
        x1, y1, x2, y2 = [max(0, min(1000, float(v))) for v in bbox]
    except (TypeError, ValueError):
        raise ValueError("bbox 元素必须是数字")
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox 非法：x2 必须大于 x1，y2 必须大于 y1")
    px = [int(x1 / 1000 * w), int(y1 / 1000 * h),
          int(x2 / 1000 * w), int(y2 / 1000 * h)]
    if px[2] - px[0] < 8 or px[3] - px[1] < 8:
        raise ValueError("bbox 过小，无法裁剪")
    return px


def crop_zoom(img, bbox, scale=2.0, min_side=448, pad_ratio=0.35):
    """裁剪 bbox 区域并放大，保证短边不小于 min_side，便于模型看清细节

    pad_ratio：自动外扩边距。实测 2B 模型给出的 bbox 经常偏出目标几十像素，
    完全按它给的坐标裁会得到一张空白图，因此向外扩 35% 提高命中率。
    """
    px = _to_px(bbox, img.width, img.height)
    pw = int((px[2] - px[0]) * pad_ratio)
    ph = int((px[3] - px[1]) * pad_ratio)
    px = [max(0, px[0] - pw), max(0, px[1] - ph),
          min(img.width, px[2] + pw), min(img.height, px[3] + ph)]
    region = img.crop(px)
    ratio = max(scale, min_side / max(region.width, region.height, 1))
    new_size = (int(region.width * ratio), int(region.height * ratio))
    return region.resize(new_size, Image.Resampling.LANCZOS)


def grid_overlay(img, step=100):
    """叠加 0~1000 归一化坐标网格，帮助模型给出更准的 bbox

    step 是归一化坐标间距。讲义示例默认 step=10 会画出 101×101 条线，
    在 512px 图上等于每 5 像素一条线，反而把画面完全盖掉，
    因此这里默认 100（每 10% 一条线），并把传入值约束在 50~250 之间。
    """
    try:
        step = int(step)
    except (TypeError, ValueError):
        step = 100
    step = max(50, min(250, step))

    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    for i in range(0, 1001, step):
        x = int(i / 1000 * w)
        y = int(i / 1000 * h)
        draw.line([(x, 0), (x, h)], fill=(255, 0, 0), width=1)
        draw.line([(0, y), (w, y)], fill=(0, 0, 255), width=1)
        # 只在坐标轴边缘标注数值，避免文字压在画面主体上
        draw.text((x + 2, 2), str(i), fill=(255, 0, 0))
        draw.text((2, y + 2), str(i), fill=(0, 0, 255))
    return canvas


def enhance(img, sharpness=1.6, contrast=1.2):
    """锐化 + 对比度增强，提升文字与边缘清晰度；参数过大会放大噪点"""
    out = img.filter(ImageFilter.SHARPEN)
    out = ImageEnhance.Sharpness(out).enhance(sharpness)
    out = ImageEnhance.Contrast(out).enhance(contrast)
    return out


TOOLS = {
    "crop_zoom": crop_zoom,
    "grid_overlay": grid_overlay,
    "enhance": enhance,
}
