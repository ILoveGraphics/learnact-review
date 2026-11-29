"""[learnact-fix] 坐标适配层：让不同坐标约定的本地模型能公平地用官方 prompt 和评测。

LEARNACT_COORD_MODE:
  pixel    (默认) 原图像素坐标，与官方代码一致；只做输出格式规范化（空格、小数）
  norm1000 0-1000 归一化坐标（Qwen3-VL 等）
  resized  smart-resize 后图像上的像素坐标（Qwen2.5-VL、UI-TARS-1.5 等）
           需与服务端一致：LEARNACT_RESIZE_FACTOR(默认28) LEARNACT_MIN_PIXELS LEARNACT_MAX_PIXELS

prompt 中出现的所有 CLICK[x,y]（演示、历史、示例）以及图像尺寸说明都会换算到模型坐标系；
模型输出的 CLICK 再换算回原图像素后参与评测。演示截图的分辨率假定与当前截图相同（同 app、同设备采集）。
"""
import math
import os
import re

CLICK_RE = re.compile(r"CLICK\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", re.IGNORECASE)
SIZE_SENT_RE = re.compile(r"Its width is \d+ pixels and its height is \d+ pixels\.")
CLICK_DESC = ('"CLICK[x,y]": Click the screen at the coordinates (x, y). '
              'x is the pixel from left to right and y is the pixel from top to bottom')


def mode():
    return os.environ.get("LEARNACT_COORD_MODE", "pixel").strip().lower()


def smart_resize(h, w):
    f = int(os.environ.get("LEARNACT_RESIZE_FACTOR", "28"))
    min_p = int(os.environ.get("LEARNACT_MIN_PIXELS", str(56 * 56)))
    max_p = int(os.environ.get("LEARNACT_MAX_PIXELS", str(28 * 28 * 16384)))
    hb = max(f, round(h / f) * f)
    wb = max(f, round(w / f) * f)
    if hb * wb > max_p:
        beta = math.sqrt(h * w / max_p)
        hb = max(f, math.floor(h / beta / f) * f)
        wb = max(f, math.floor(w / beta / f) * f)
    elif hb * wb < min_p:
        beta = math.sqrt(min_p / (h * w))
        hb = math.ceil(h * beta / f) * f
        wb = math.ceil(w * beta / f) * f
    return hb, wb


def model_frame(w, h):
    """返回 (模型坐标系宽, 高)。"""
    m = mode()
    if m == "norm1000":
        return 1000, 1000
    if m == "resized":
        hb, wb = smart_resize(h, w)
        return wb, hb
    return w, h


def _sub_clicks(text, sx, sy):
    def rep(mo):
        x, y = float(mo.group(1)), float(mo.group(2))
        return f"CLICK[{int(round(x * sx))},{int(round(y * sy))}]"
    return CLICK_RE.sub(rep, text)


def adapt_prompt(prompt, w, h):
    if mode() == "pixel":
        return prompt
    mw, mh = model_frame(w, h)
    out = _sub_clicks(prompt, mw / w, mh / h)
    if mode() == "norm1000":
        out = SIZE_SENT_RE.sub("Coordinates are normalized to a 0-1000 range on both axes.", out)
        out = out.replace(CLICK_DESC, '"CLICK[x,y]": Click the screen at (x, y), where x and y are '
                                      'normalized to 0-1000 (0 = left/top edge, 1000 = right/bottom edge)')
    else:
        out = SIZE_SENT_RE.sub(f"Its width is {mw} pixels and its height is {mh} pixels.", out)
    return out


def adapt_prediction(pred, w, h):
    """把模型输出的 CLICK 换算回原图像素，并统一为 CLICK[x,y] 整数格式。"""
    if not pred:
        return pred
    mw, mh = model_frame(w, h)
    return _sub_clicks(pred, w / mw, h / mh)
