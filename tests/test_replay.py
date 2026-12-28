"""核心约定：清单能重现成图；整份清单平移，画面只跟着平移。"""

from pathlib import Path

import numpy as np
import pytest

from inkwash.paths import LIBRARY, ROOT

if not list((LIBRARY / "色块图集").glob("*.png")):
    pytest.skip("缺少图集，先运行 uv run inkwash build --out library", allow_module_level=True)

from inkwash.imaging import imread
from inkwash.library import IM, WM
from inkwash.paint import load_inputs, paint
from inkwash.pigments import PG
from inkwash.render import load_list, render

EX: Path = ROOT / "examples"


def test_library_size():
    assert (len(IM), len(WM), len(PG)) == (22860, 8526, 660)


def test_replay_matches_saved_image():
    got = render(*load_list(EX / "粗线稿拼成_清单.csv"))[..., ::-1].astype(int)
    diff = np.abs(got - imread(EX / "粗线稿拼成.png"))
    assert diff.max() <= 2  # 同一台机器上为 0；不同处理器的浮点舍入可差一两级


def test_paint_is_deterministic():
    args = load_inputs(EX / "粗线稿.png", EX / "平涂分区.png", EX / "阴影分级.png")
    first, second = paint(*args), paint(*args)
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))


def test_translation_only():
    ink, wash, h, w = load_list(EX / "粗线稿拼成_清单.csv")
    dx, dy, m = 23, -41, 60
    moved = [a + np.array([0, dx, dy] + [0] * (a.shape[1] - 3), a.dtype) for a in (ink, wash)]
    a = render(ink, wash, h, w, only="A")
    b = render(*moved, h, w, only="A")
    assert np.array_equal(a[m:-m, m:-m], b[m + dy : h - m + dy, m + dx : w - m + dx])
