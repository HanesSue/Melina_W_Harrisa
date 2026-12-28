"""命令行入口。"""

import argparse
from pathlib import Path


def _save(out, ink, wash, h, w):
    from .imaging import imwrite
    from .render import render, save_list

    out.parent.mkdir(parents=True, exist_ok=True)
    save_list(f"{out}_清单.csv", ink, wash, h, w)
    imwrite(f"{out}.png", render(ink, wash, h, w)[..., ::-1])
    print(f"{len(ink)} 笔，{len(wash)} 块 -> {out}.png")


def paint_cmd(a):
    from .paint import load_inputs, paint

    line, flat, shade = load_inputs(a.line, a.flat, a.shade)
    _save(a.out, *paint(line, flat, shade, hatch_deg=a.hatch, seed=a.seed), *line.shape)


def replay_cmd(a):
    from .imaging import imwrite
    from .render import load_list, render

    imwrite(a.out, render(*load_list(a.placements))[..., ::-1])


def rebuild_cmd(a):
    import numpy as np

    from .imaging import imread, imwrite
    from .rebuild import rebuild

    rgb = imread(a.image)[..., 2::-1]
    ink, wash, line = rebuild(rgb, a.zones)
    _save(a.out, ink, wash, *rgb.shape[:2])
    imwrite(f"{a.out}_线稿.png", np.uint8(255 - line * 230))


def build_cmd(a):
    from .build import ink, wash

    ink.build(a.out)
    wash.build(a.out)


def main():
    p = argparse.ArgumentParser(prog="inkwash", description=__doc__)
    s = p.add_subparsers(required=True)
    c = s.add_parser("paint", help="粗线稿、平涂分区、阴影分级 -> 成图与清单")
    for n in ("line", "flat", "shade", "out"):
        c.add_argument(n, type=Path)
    c.add_argument("--hatch", type=float, default=62, help="排线方向，度")
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(run=paint_cmd)
    c = s.add_parser("replay", help="凭放置清单重画")
    c.add_argument("placements", type=Path)
    c.add_argument("out", type=Path)
    c.set_defaults(run=replay_cmd)
    c = s.add_parser("rebuild", help="用实例库重建一张现有的图")
    c.add_argument("image", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--zones", type=int, default=36, help="色区数")
    c.set_defaults(run=rebuild_cmd)
    c = s.add_parser("build", help="从母样重建图集与索引")
    c.add_argument("--out", type=Path, required=True, help="输出目录；写到 library 会替换现有图集")
    c.set_defaults(run=build_cmd)
    a = p.parse_args()
    a.run(a)
