# inkwash

从实例库取笔画和色块，只靠整数像素平移，拼出钢笔速写加透明水彩的画面。每张成图都附一份放置清单，凭清单可以重画。

## 开始

需要 [uv](https://docs.astral.sh/uv/) 和 C 编译器（Mac 上运行 `xcode-select --install`）。首次运行会编译 `core.c` 并缓存图集，存放在 `~/.cache/inkwash`。

```
uv sync
uv run pytest
uv run inkwash paint examples/粗线稿.png examples/平涂分区.png examples/阴影分级.png out/示例
uv run inkwash replay out/示例_清单.csv out/重画.png
```

代码风格由 ruff 管理，规则写在 `pyproject.toml`。提交前运行：

```
uv run ruff check --fix
uv run ruff format
```

项目若放在 iCloud 同步的文件夹（例如桌面）里，先执行 `export UV_PROJECT_ENVIRONMENT=.venv.nosync`，以免虚拟环境被同步。

`uv run inkwash --help` 列出全部命令。输入图的画法要求见 [docs/实例库.md](docs/实例库.md)。

## 目录

| 位置 | 内容 |
|---|---|
| `src/inkwash/` | 代码 |
| `tests/` | 自动测试 |
| `library/` | 实例库：母样、图集、索引、颜料表、总览 |
| `examples/` | 示例输入、成图与清单 |
| `docs/` | [作画技法参照](docs/作画技法参照.md)、[实例库说明](docs/实例库.md) |
| `artwork/` | 绘画成品与制作过程，与代码无关 |

`artwork/` 下分为：

| 位置 | 内容 |
|---|---|
| `设定图/` | `polishedversion_*` 各版，最新为 `polishedversion_chat_v11.png` |
| `场景/` | `malechestv2_corrected_v1` 到 `v4` |
| `过程/` | `parts5` 到 `parts11`、`refine`，合成脚本与中间图 |
| `技法样例/`、`技法样例_分级/` | Gemini 画的技法样例与分级指令 |
| `gemini-skill/` | Gemini 技能 `image-generate-edit` 的源文件、历史版本与测试记录 |
| `CLAUDE_HANDOFF.md` | 第六版时的交接说明，其中的路径是整理前的位置 |

## 代码结构

| 模块 | 作用 |
|---|---|
| `library.py`、`pigments.py` | 读入实例与颜料 |
| `strokes.py` | 线稿 → 骨架 → 弧段 → 笔画实例，含排线 |
| `washes.py` | 用色块铺满区域，再融成一层 |
| `render.py` | 按清单合成，读写清单 |
| `paint.py`、`rebuild.py` | 由三张输入图作画；重建现有的图 |
| `build/` | 从母样重建图集 |
| `core.c`、`native.py` | 逐像素计算的 C 部分及其编译 |
