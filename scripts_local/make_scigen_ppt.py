"""Generate SCIGEN project summary PowerPoint (Chinese)."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "SCIGEN_Project_Summary.pptx"

NAVY = RGBColor(0x0B, 0x1F, 0x3A)
TEAL = RGBColor(0x1A, 0x6B, 0x7A)
ACCENT = RGBColor(0xC4, 0x5C, 0x26)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF5, 0xF7, 0xFA)
DARK = RGBColor(0x1E, 0x29, 0x3B)
GRAY = RGBColor(0x4B, 0x55, 0x63)
MUTED = RGBColor(0x6B, 0x72, 0x80)
SLATE = RGBColor(0xCB, 0xD5, 0xE1)
CYAN = RGBColor(0xA8, 0xD5, 0xDE)
CARD_LINE = RGBColor(0xE5, 0xE7, 0xEB)

TOTAL = 13


def set_run(run, size=18, bold=False, color=DARK, font="Microsoft YaHei"):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    run.font.name = font
    try:
        run._r.rPr.rFonts.set(qn("w:eastAsia"), font)
    except Exception:
        pass


def add_bg(slide, prs, color=NAVY):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    sp_tree = slide.shapes._spTree
    sp = shape._element
    sp_tree.remove(sp)
    sp_tree.insert(2, sp)


def add_bar(slide, prs, top=True):
    if top:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(0.08)
        )
    else:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            0,
            prs.slide_height - Inches(0.08),
            prs.slide_width,
            Inches(0.08),
        )
    bar.fill.solid()
    bar.fill.fore_color.rgb = TEAL
    bar.line.fill.background()


def add_title_box(
    slide, text, left, top, width, height, size=32, bold=True, color=DARK, align=PP_ALIGN.LEFT
):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    set_run(run, size=size, bold=bold, color=color)
    return box


def add_body(slide, lines, left, top, width, height, size=16, color=DARK):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(6)
        run = p.add_run()
        run.text = line
        set_run(run, size=size, bold=False, color=color)
    return box


def add_card(slide, left, top, width, height):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = WHITE
    shape.line.color.rgb = CARD_LINE
    return shape


def footer(slide, page):
    box = slide.shapes.add_textbox(Inches(11.5), Inches(7.05), Inches(1.5), Inches(0.3))
    tf = box.text_frame
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    run = p.add_run()
    run.text = f"{page} / {TOTAL}"
    set_run(run, size=11, color=MUTED)


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1 Title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, NAVY)
    stripe = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, Inches(5.6), prs.slide_width, Inches(1.9)
    )
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = RGBColor(0x0E, 0x2A, 0x4A)
    stripe.line.fill.background()
    add_title_box(s, "SCIGEN", Inches(0.9), Inches(2.0), Inches(11), Inches(0.8), size=54, color=WHITE)
    add_title_box(
        s,
        "结构约束集成生成模型 · 项目总结",
        Inches(0.9),
        Inches(2.85),
        Inches(11),
        Inches(0.6),
        size=28,
        color=CYAN,
    )
    add_body(
        s,
        [
            "Structural Constraint Integration in the GENerative model",
            "面向量子材料发现的扩散生成框架  |  Nature Materials (2025)",
        ],
        Inches(0.9),
        Inches(3.7),
        Inches(11),
        Inches(1.0),
        size=16,
        color=SLATE,
    )
    add_body(
        s,
        ["仓库总结汇报  ·  方法 / 结构 / 工作流 / GNN 评估 / 参数 / 数据"],
        Inches(0.9),
        Inches(6.1),
        Inches(11),
        Inches(0.4),
        size=14,
        color=MUTED,
    )

    # 2 Agenda
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(s, "目录", Inches(0.8), Inches(0.4), Inches(10), Inches(0.6), size=32, color=NAVY)
    items = [
        ("01", "研究背景与动机"),
        ("02", "核心方法：硬 Mask 约束采样"),
        ("03", "支持的结构约束类型"),
        ("04", "仓库结构与工作流"),
        ("05", "关键参数与配置"),
        ("06", "实验结果与公开数据"),
        ("07", "GNN 稳定性评估（新增）"),
        ("08", "总结与展望"),
    ]
    for i, (num, title) in enumerate(items):
        y = Inches(1.15) + Inches(0.62) * i
        add_title_box(s, num, Inches(1.0), y, Inches(1.0), Inches(0.5), size=20, color=TEAL)
        add_title_box(s, title, Inches(2.2), y, Inches(9), Inches(0.5), size=20, color=DARK)
    footer(s, 2)

    # 3 Background
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(s, "研究背景与动机", Inches(0.8), Inches(0.35), Inches(11), Inches(0.55), size=30, color=NAVY)
    cards = [
        ("问题", "有机分子生成已很成熟，但功能无机/量子材料仍稀缺；\n几何图案（Kagome、蜂窝等）与物性高度相关。"),
        ("挑战", "普通扩散模型难以稳定产出目标晶格 motif；\n对称/几何条件难以直接写进无条件生成器。"),
        ("思路", "不改训练目标，在采样每一步把约束结构\n硬掩码进去噪结果，实现条件生成。"),
    ]
    colors = [TEAL, ACCENT, NAVY]
    for i, (h, body) in enumerate(cards):
        x = Inches(0.7) + Inches(4.1) * i
        add_card(s, x, Inches(1.2), Inches(3.85), Inches(3.8))
        accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, Inches(1.2), Inches(3.85), Inches(0.12))
        accent.fill.solid()
        accent.fill.fore_color.rgb = colors[i]
        accent.line.fill.background()
        add_title_box(s, h, x + Inches(0.25), Inches(1.5), Inches(3.3), Inches(0.45), size=20, color=NAVY)
        add_body(s, body.split("\n"), x + Inches(0.25), Inches(2.15), Inches(3.3), Inches(2.4), size=15, color=GRAY)
    add_body(
        s,
        ["一句话：SCIGEN = DiffCSP 风格晶体扩散 + 结构约束 Mask，用于量子材料候选发现。"],
        Inches(0.8),
        Inches(5.4),
        Inches(11.5),
        Inches(0.8),
        size=16,
        color=DARK,
    )
    footer(s, 3)

    # 4 Method
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(s, "核心方法：硬 Mask 约束采样", Inches(0.8), Inches(0.35), Inches(11), Inches(0.55), size=28, color=NAVY)
    add_body(
        s,
        [
            "晶体表示：M = (L 晶格, F 分数坐标, A 原子类型)",
            "每一步采样：M ← m ⊙ Mᶜ + (1−m) ⊙ Mᵘ",
            "  · Mᶜ：约束分支（预扩散到当前 t 的已知 AL 结构）",
            "  · Mᵘ：无约束分支（基座扩散模型去噪）",
            "  · m：mask_l / mask_x / mask_t（晶格 / 坐标 / 类型）",
            "",
            "重要性质：无需额外训练；等价于从原分布做条件采样；",
            "t→0 时约束位点严格回到设定位置。",
        ],
        Inches(0.9),
        Inches(1.15),
        Inches(7.2),
        Inches(4.5),
        size=17,
        color=DARK,
    )
    add_card(s, Inches(8.5), Inches(1.2), Inches(4.2), Inches(2.0))
    add_title_box(s, "不是什么", Inches(8.75), Inches(1.35), Inches(3.7), Inches(0.4), size=16, color=ACCENT)
    add_body(
        s,
        ["不是 soft penalty / λ·L_phys", "不是在训练 loss 里加约束项"],
        Inches(8.75),
        Inches(1.85),
        Inches(3.7),
        Inches(1.1),
        size=14,
        color=GRAY,
    )
    add_card(s, Inches(8.5), Inches(3.5), Inches(4.2), Inches(2.3))
    add_title_box(s, "是什么", Inches(8.75), Inches(3.65), Inches(3.7), Inches(0.4), size=16, color=TEAL)
    add_body(
        s,
        ["采样阶段硬约束合并", "约束位置由 frac_known 定义", "键长/晶格由 bond_len 与 a,b scale 决定"],
        Inches(8.75),
        Inches(4.15),
        Inches(3.7),
        Inches(1.4),
        size=14,
        color=GRAY,
    )
    footer(s, 4)

    # 5 Constraints
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(s, "结构约束类型与位点", Inches(0.8), Inches(0.35), Inches(11), Inches(0.55), size=28, color=NAVY)
    add_body(
        s,
        ["定义位置：script/sc_utils.py  ·  字段 frac_known（分数坐标）"],
        Inches(0.8),
        Inches(0.95),
        Inches(11),
        Inches(0.4),
        size=15,
        color=MUTED,
    )
    rows = [
        ("tri 三角", "(0,0,z)"),
        ("hon 蜂窝", "(1/3,2/3,z) (2/3,1/3,z)"),
        ("kag Kagome", "(0,0,z) (0.5,0,z) (0,0.5,z)"),
        ("sqr 方形", "(0,0,z)"),
        ("lieb Lieb", "同 kag 三点"),
        ("van 无约束", "mask 全 0"),
    ]
    for i, (name, frac) in enumerate(rows):
        col = i % 3
        row = i // 3
        x = Inches(0.7) + Inches(4.1) * col
        y = Inches(1.5) + Inches(2.0) * row
        add_card(s, x, y, Inches(3.85), Inches(1.75))
        add_title_box(s, name, x + Inches(0.25), y + Inches(0.25), Inches(3.3), Inches(0.4), size=18, color=NAVY)
        add_body(s, [frac], x + Inches(0.25), y + Inches(0.8), Inches(3.3), Inches(0.7), size=14, color=GRAY)
    add_body(
        s,
        ["另有 elt / sns / tsq / srt / snh / trh 等 Archimedean 变体；自定义可继承 SC_Template。"],
        Inches(0.8),
        Inches(5.7),
        Inches(11.5),
        Inches(0.6),
        size=14,
        color=MUTED,
    )
    footer(s, 5)

    # 6 Repo
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(s, "仓库结构", Inches(0.8), Inches(0.35), Inches(11), Inches(0.55), size=28, color=NAVY)
    modules = [
        ("scigen/", "核心包：训练入口 run.py、\ndiffusion_w_type、CSPNet、数据模块"),
        ("script/", "约束定义、生成、CIF、\n预筛选、轨迹动画"),
        ("api/", "FastAPI：异步生成 +\nGNN 评估 /screen"),
        ("gnn_eval/", "稳定性 / ehull / 磁性\nGNN 预筛选模型"),
        ("conf/", "Hydra 配置：data / model / train"),
        ("core_mask/", "从零复现 mask 合并与\nDiffCSP 风格采样（对照用）"),
    ]
    for i, (name, desc) in enumerate(modules):
        col = i % 3
        row = i // 3
        x = Inches(0.7) + Inches(4.1) * col
        y = Inches(1.15) + Inches(2.5) * row
        add_card(s, x, y, Inches(3.85), Inches(2.2))
        add_title_box(s, name, x + Inches(0.25), y + Inches(0.3), Inches(3.3), Inches(0.45), size=18, color=TEAL)
        add_body(s, desc.split("\n"), x + Inches(0.25), y + Inches(0.9), Inches(3.3), Inches(1.0), size=14, color=GRAY)
    footer(s, 6)

    # 7 Workflow
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(s, "典型工作流", Inches(0.8), Inches(0.35), Inches(11), Inches(0.55), size=28, color=NAVY)
    steps = [
        ("1 环境", ".env 配置\nPROJECT_ROOT\nHYDRA / WANDB"),
        ("2 模型", "训练或下载\nmodels/mp_20"),
        ("3 生成", "gen_mul.py\n选 sc / 元素"),
        ("4 导出", "save_cif.py\neval_gen_<label>/"),
        ("5 筛选", "GNN 评估\neval_screen / API"),
        ("6 可视化", "traj_movie.py\n轨迹 GIF"),
    ]
    for i, (h, b) in enumerate(steps):
        x = Inches(0.5) + Inches(2.1) * i
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(1.5), Inches(1.95), Inches(3.2))
        shape.fill.solid()
        shape.fill.fore_color.rgb = WHITE
        shape.line.color.rgb = CARD_LINE
        topc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, Inches(1.5), Inches(1.95), Inches(0.7))
        topc.fill.solid()
        topc.fill.fore_color.rgb = TEAL if i % 2 == 0 else NAVY
        topc.line.fill.background()
        add_title_box(
            s, h, x + Inches(0.08), Inches(1.6), Inches(1.8), Inches(0.5), size=15, color=WHITE, align=PP_ALIGN.CENTER
        )
        add_body(s, b.split("\n"), x + Inches(0.12), Inches(2.5), Inches(1.7), Inches(1.8), size=13, color=GRAY)
        if i < 5:
            add_title_box(s, "→", x + Inches(1.85), Inches(2.7), Inches(0.3), Inches(0.4), size=18, color=TEAL)
    add_body(
        s,
        [
            "CIF：models/mp_20/eval_gen_<label>/   ·  筛选后：gen_<label>_filtered/",
            "API：POST /api/generate → 可选 POST /api/screen → 轮询 jobs/{id} → 取 CIF",
        ],
        Inches(0.8),
        Inches(5.2),
        Inches(11.5),
        Inches(1.2),
        size=15,
        color=DARK,
    )
    footer(s, 7)

    # 8 Params
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(s, "关键参数速查", Inches(0.8), Inches(0.35), Inches(11), Inches(0.55), size=28, color=NAVY)
    add_card(s, Inches(0.6), Inches(1.1), Inches(6.0), Inches(5.4))
    add_title_box(s, "训练损失权重（非约束惩罚）", Inches(0.9), Inches(1.3), Inches(5.4), Inches(0.45), size=18, color=NAVY)
    add_body(
        s,
        [
            "cost_lattice = 1.0",
            "cost_coord   = 1.0",
            "cost_type    = 20.0",
            "timesteps    = 1000",
            "radius       = 7.0 Å",
            "max_neighbors= 20",
            "σ: 0.005 → 0.5 (wrapped)",
            "",
            "loss = Σ costᵢ · Lᵢ",
        ],
        Inches(0.9),
        Inches(1.95),
        Inches(5.4),
        Inches(4.2),
        size=16,
        color=GRAY,
    )
    add_card(s, Inches(6.9), Inches(1.1), Inches(5.8), Inches(5.4))
    add_title_box(s, "生成约束参数", Inches(7.2), Inches(1.3), Inches(5.2), Inches(0.45), size=18, color=NAVY)
    add_body(
        s,
        [
            "frac_z     = 0.5   # 约束层高度",
            "c_scale    = None  # c 轴缩放",
            "c_vert     = False # c 是否竖直",
            "bond_len   # KDE / 金属半径采样",
            "use_min_bond_len = False",
            "  min = 2 × metallic_radius",
            "step_lr ≈ 1e-5  # Langevin",
            "a,b scale：tri=1, hon=√3, kag=2",
            "",
            "硬合并：无 λ 惩罚项",
        ],
        Inches(7.2),
        Inches(1.95),
        Inches(5.2),
        Inches(4.2),
        size=16,
        color=GRAY,
    )
    footer(s, 8)

    # 9 Results
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(s, "公开结果与数据规模", Inches(0.8), Inches(0.35), Inches(11), Inches(0.55), size=28, color=NAVY)
    stats = [
        ("~1000 万", "生成结构总量"),
        ("~101 万", "四级预筛选存活"),
        ("~2.5 万", "DFT 弛豫结构"),
        (">50%", "DFT 优化通过率级"),
    ]
    for i, (n, lab) in enumerate(stats):
        x = Inches(0.7) + Inches(3.1) * i
        add_card(s, x, Inches(1.3), Inches(2.9), Inches(2.4))
        add_title_box(
            s, n, x + Inches(0.15), Inches(1.6), Inches(2.6), Inches(0.7), size=28, color=TEAL, align=PP_ALIGN.CENTER
        )
        add_title_box(
            s, lab, x + Inches(0.15), Inches(2.5), Inches(2.6), Inches(0.7), size=14, color=GRAY, align=PP_ALIGN.CENTER
        )
    add_body(
        s,
        [
            "实验验证：合成并表征 TiPd0.22Bi0.88（顺磁）、Ti0.5Pd1.5Sb（抗磁）等候选。",
            "数据：Figshare doi:10.6084/m9.figshare.c.7283062",
            "论文：Nature Materials / arXiv:2407.04557",
        ],
        Inches(0.8),
        Inches(4.2),
        Inches(11.5),
        Inches(1.8),
        size=16,
        color=DARK,
    )
    footer(s, 9)

    # 10 GNN overview
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(
        s, "GNN 稳定性评估：定位与作用", Inches(0.8), Inches(0.3), Inches(11.5), Inches(0.5), size=26, color=NAVY
    )
    add_body(
        s,
        ["生成产出候选晶体；GNN 评估是后处理预筛选，缩小更可能合理/稳定的结构集合。"],
        Inches(0.8),
        Inches(0.9),
        Inches(11.5),
        Inches(0.4),
        size=15,
        color=MUTED,
    )
    flow = [
        ("① 生成", "约束扩散\n全部候选 CIF", TEAL),
        ("② GNN 评估", "SMACT + 占有率\n+ 双 stab GNN", ACCENT),
        ("③ 结果", "filtered CIF\n用于问答 / 分析", NAVY),
    ]
    for i, (h, b, c) in enumerate(flow):
        x = Inches(0.7) + Inches(4.15) * i
        add_card(s, x, Inches(1.45), Inches(3.9), Inches(2.55))
        accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, Inches(1.45), Inches(3.9), Inches(0.1))
        accent.fill.solid()
        accent.fill.fore_color.rgb = c
        accent.line.fill.background()
        add_title_box(s, h, x + Inches(0.2), Inches(1.7), Inches(3.5), Inches(0.4), size=18, color=NAVY)
        add_body(s, b.split("\n"), x + Inches(0.2), Inches(2.25), Inches(3.5), Inches(1.3), size=15, color=GRAY)
        if i < 2:
            add_title_box(s, "→", x + Inches(3.75), Inches(2.4), Inches(0.35), Inches(0.4), size=18, color=TEAL)
    add_card(s, Inches(0.7), Inches(4.25), Inches(5.9), Inches(2.35))
    add_title_box(s, "是什么 / 不是什么", Inches(0.95), Inches(4.4), Inches(5.4), Inches(0.4), size=16, color=TEAL)
    add_body(
        s,
        [
            "· 代理模型快速预筛选（秒～分钟级）",
            "· 与生成解耦：不会在每次生成时自动跑",
            "· 不是 DFT / 实验结论；通过 ≠ 一定稳定",
        ],
        Inches(0.95),
        Inches(4.9),
        Inches(5.4),
        Inches(1.5),
        size=14,
        color=GRAY,
    )
    add_card(s, Inches(6.85), Inches(4.25), Inches(5.8), Inches(2.35))
    add_title_box(s, "何时使用", Inches(7.1), Inches(4.4), Inches(5.3), Inches(0.4), size=16, color=ACCENT)
    add_body(
        s,
        [
            "· 小程序：生成完成后点「GNN稳定性评估」",
            "· 命令行：python script/eval_screen.py --label …",
            "· API：POST /api/screen（job_id 来自生成任务）",
        ],
        Inches(7.1),
        Inches(4.9),
        Inches(5.3),
        Inches(1.5),
        size=14,
        color=GRAY,
    )
    footer(s, 10)

    # 11 GNN pipeline
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(
        s, "GNN 评估管线：过滤步骤与模型", Inches(0.8), Inches(0.3), Inches(11.5), Inches(0.5), size=26, color=NAVY
    )
    add_body(
        s,
        [
            "输入：models/mp_20/eval_gen_<label>.pt",
            "输出：models/mp_20/gen_<label>_filtered/（CIF + 日志）",
            "实现：script/eval_screen.py  ·  权重：gnn_eval/models/",
        ],
        Inches(0.8),
        Inches(0.9),
        Inches(11.5),
        Inches(0.85),
        size=14,
        color=MUTED,
    )
    stages = [
        ("[1] SMACT", "价态 / 电荷中性\n粗检不合理组成"),
        ("[2] 占有率", "occupy_ratio < 1.7\n去掉过度重叠"),
        ("[3] stab A", "stab_240409-113155\n稳定性分类"),
        ("[4] stab B", "stab_240402-111754\n稳定性分类"),
    ]
    for i, (h, b) in enumerate(stages):
        x = Inches(0.55) + Inches(3.15) * i
        shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(1.95), Inches(3.0), Inches(2.35))
        shape.fill.solid()
        shape.fill.fore_color.rgb = WHITE
        shape.line.color.rgb = CARD_LINE
        topc = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, Inches(1.95), Inches(3.0), Inches(0.55))
        topc.fill.solid()
        topc.fill.fore_color.rgb = TEAL if i < 2 else NAVY
        topc.line.fill.background()
        add_title_box(
            s, h, x + Inches(0.1), Inches(2.02), Inches(2.8), Inches(0.45), size=15, color=WHITE, align=PP_ALIGN.CENTER
        )
        add_body(s, b.split("\n"), x + Inches(0.2), Inches(2.7), Inches(2.6), Inches(1.3), size=14, color=GRAY)
        if i < 3:
            add_title_box(s, "→", x + Inches(2.85), Inches(2.9), Inches(0.3), Inches(0.4), size=16, color=TEAL)
    add_body(
        s,
        [
            "串联 AND：后级只看前级通过的结构；两个 stab 都判通过才保留。",
            "模型：equivariant GNN 二分类（e3nn）；论文配套预训练权重（Figshare 27887097）。",
            "可选扩展（API 已预留，小程序默认未开）：--screen_mag 磁性；--screen_thermo 热力学/ehull。",
            "局限：代理筛选 ≠ DFT；小样本通过率波动大；服务重启后需重新生成再评估（job 在内存）。",
        ],
        Inches(0.8),
        Inches(4.55),
        Inches(11.5),
        Inches(2.0),
        size=14,
        color=DARK,
    )
    footer(s, 11)

    # 12 GNN API + miniprogram
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, LIGHT)
    add_bar(s, prs, True)
    add_title_box(
        s, "GNN 评估接入：API 与微信小程序", Inches(0.8), Inches(0.3), Inches(11.5), Inches(0.5), size=26, color=NAVY
    )
    add_card(s, Inches(0.6), Inches(1.05), Inches(6.1), Inches(5.5))
    add_title_box(s, "服务端调用链", Inches(0.9), Inches(1.25), Inches(5.5), Inches(0.4), size=18, color=NAVY)
    add_body(
        s,
        [
            "小程序「结构」页",
            "  ↓ Flask  /api/mini/scigen/*",
            "  ↓ SCIGEN FastAPI :8001",
            "",
            "生成：POST /api/generate",
            "评估：POST /api/screen",
            "  { job_id, screen_mag, screen_thermo }",
            "",
            "轮询：GET /api/jobs/{id}",
            "结构：GET .../structures → CIF",
            "",
            "screen 任务 kind=screen，新建 job_id；",
            "cif_dir → gen_<label>_filtered/",
            "子进程跑 eval_screen.py（scigen 环境）",
        ],
        Inches(0.9),
        Inches(1.8),
        Inches(5.5),
        Inches(4.5),
        size=14,
        color=GRAY,
    )
    add_card(s, Inches(6.95), Inches(1.05), Inches(5.7), Inches(5.5))
    add_title_box(s, "小程序交互", Inches(7.25), Inches(1.25), Inches(5.2), Inches(0.4), size=18, color=NAVY)
    add_body(
        s,
        [
            "1. 选择结构类型 / 元素 / 数量 →「生成」",
            "2. 等待扩散完成，展示候选结构列表",
            "3. 点绿色「GNN稳定性评估」",
            "4. 轮询进度 → 展示保留数量",
            "5. 对筛选后结构点「用于问答」",
            "",
            "按钮出现条件：生成成功且有结构",
            "默认：仅双 stab 稳定性（无 mag/thermo）",
            "",
            "CLI 等价：",
            "  python script/eval_screen.py",
            "    --label <生成 label>",
            "",
            "依赖：stab_*.torch 已放入 gnn_eval/models/",
        ],
        Inches(7.25),
        Inches(1.8),
        Inches(5.2),
        Inches(4.5),
        size=14,
        color=GRAY,
    )
    footer(s, 12)

    # 13 Summary
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_bg(s, prs, NAVY)
    add_title_box(s, "总结", Inches(0.9), Inches(1.1), Inches(11), Inches(0.7), size=36, color=WHITE)
    add_body(
        s,
        [
            "· SCIGEN 在扩散采样中注入几何约束，面向量子材料 motif 可控生成",
            "· 机制是硬 Mask，而非物理惩罚项；无需为约束重训基座模型",
            "· 仓库覆盖：训练 → 生成 → CIF → GNN 稳定性评估 → 可视化 → API / 小程序",
            "· GNN 评估：SMACT + 占有率 + 双 stab 模型串联筛选；与生成解耦、可按需触发",
            "· 本地可扩展：自定义约束、thermo/mag 筛选、core_mask 对照",
        ],
        Inches(0.9),
        Inches(2.0),
        Inches(11.5),
        Inches(3.0),
        size=17,
        color=SLATE,
    )
    add_body(
        s,
        ["Thank you  ·  Questions?"],
        Inches(0.9),
        Inches(5.5),
        Inches(11),
        Inches(0.6),
        size=24,
        color=CYAN,
    )
    footer(s, 13)

    prs.save(str(OUT))
    print(f"Saved: {OUT}")
    print(f"Slides: {len(prs.slides)}")


if __name__ == "__main__":
    main()
