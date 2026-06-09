#!/usr/bin/env python3
"""Build a Word report for the generated volcano planning figures."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from PIL import Image


OUTPUT = "volcano_planning_figures_report.docx"
PREVIEW_DIR = "figure_report_assets"
BODY_FONT = "Microsoft YaHei"
LATIN_FONT = "Arial"


FIGURES = [
    {
        "file": "simple_truncated_cone_with_ground.png",
        "title": "单圆台地形",
        "desc": "早期单圆台测试地形。它展示一个平滑圆台和周围平面，是后续坡面可通行性计算的基础几何示例。",
    },
    {
        "file": "traversability_ground_to_top.png",
        "title": "单圆台 X-Y-Theta 可通行性体",
        "desc": "单圆台场景中的状态空间体素图。绿色表示某个 x-y-theta 状态可通行，红色表示不可通行，用于检查坡面方向约束如何随 theta 变化。",
    },
    {
        "file": "traversability_ground_to_top_xyz.png",
        "title": "单圆台 XYZ 路径投影",
        "desc": "把单圆台 x-y-theta 规划结果投影回真实 XYZ 地形后得到的路径图，用来检查状态空间中的路线落到地形表面后是否合理。",
    },
    {
        "file": "traversability_directional_derivative.gif",
        "title": "方向导数可通行性动画",
        "desc": "动画展示不同 theta 方向下坡面方向导数和可通行区域的变化。Word 中插入的是动画中间帧预览，完整动画见同名 GIF 文件。",
    },
    {
        "file": "two_frustum_terrain.png",
        "title": "双圆台 XYZ 地形",
        "desc": "当前默认双圆台地形。两个平台和中间地面构成主要实验环境，后续路径和探索结果都会投影到这个真实 XYZ 地形上检查。",
    },
    {
        "file": "two_frustum_xytheta_traversability.png",
        "title": "双圆台 X-Y-Theta 可通行性体",
        "desc": "默认双圆台场景的 x-y-theta 可通行性体。绿色体素是允许状态，红色体素是不可通行状态，蓝色线表示规划得到的 x-y-theta 路径。",
    },
    {
        "file": "two_frustum_xyz_path_projection.png",
        "title": "双圆台 XYZ 路径投影",
        "desc": "把默认 x-y-theta 路径投影回双圆台地形后的 XYZ 图，用来确认状态空间路径在真实地形上的空间走向。",
    },
    {
        "file": "compare_xytheta_paths.png",
        "title": "严格终点姿态与忽略终点姿态对比：X-Y-Theta",
        "desc": "红色路径要求终点 x-y-theta 严格匹配；绿色路径只要求到达目标 x-y，终点 theta 不重要。该图用于比较终点 theta 约束对状态空间路径的影响。",
    },
    {
        "file": "compare_xyz_paths.png",
        "title": "严格终点姿态与忽略终点姿态对比：XYZ",
        "desc": "与上一张图对应，但投影回真实 XYZ 地形。它用于检查两种终点约束在真实地形上的路线差异。",
    },
    {
        "file": "exploration_xyz_path.png",
        "title": "探索式规划最终 XYZ 路径",
        "desc": "无先验全局地图设置下，机器人边探索边重规划后得到的最终路径，并投影在双圆台 XYZ 地形上。",
    },
    {
        "file": "exploration_known_map.png",
        "title": "探索式规划最终已知地图",
        "desc": "探索结束后的 known/frontier 地图。灰色是未知，绿色是已知可通行，红色是已知不可通行，黄色是 frontier 边界。",
    },
    {
        "file": "exploration_walk.gif",
        "title": "探索过程动画：Known Map + XYZ",
        "desc": "左侧显示 known/frontier 地图逐步扩张，右侧显示机器人在 XYZ 地形上移动。Word 中插入的是动画中间帧预览，完整动画见同名 GIF 文件。",
    },
    {
        "file": "exploration_xytheta_walk.gif",
        "title": "探索过程动画：X-Y-Theta",
        "desc": "显示机器人在 x-y-theta 状态空间中的探索过程。蓝线是已执行路径，橙色点是当前状态，黄色点是 frontier columns，黑色竖线是目标 x-y 对应的所有 theta。",
    },
    {
        "file": "cylindrical_exploration_xyz_path.png",
        "title": "柱坐标副本：XYZ 路径",
        "desc": "柱坐标实验副本使用同一条探索规划结果，并把最终路径投影到 XYZ 地形上，作为与普通探索脚本一致的地形检查图。",
    },
    {
        "file": "cylindrical_exploration_known_map.png",
        "title": "柱坐标副本：最终已知地图",
        "desc": "柱坐标实验副本对应的最终 known/frontier 地图。它与普通探索地图含义一致，用于说明柱坐标视图并没有改变探索地图本身。",
    },
    {
        "file": "cylindrical_exploration_walk.gif",
        "title": "柱坐标副本动画：Known Map + XYZ",
        "desc": "柱坐标实验副本中的普通探索动画，左侧是 known/frontier，右侧是 XYZ 地形。Word 中插入的是动画中间帧预览。",
    },
    {
        "file": "cylindrical_exploration_xytheta_walk.gif",
        "title": "柱坐标副本动画：原始 X-Y-Theta",
        "desc": "柱坐标实验副本仍保留原始 x-y-theta 视角，方便把柱坐标视图与原状态空间视图直接对照。",
    },
    {
        "file": "cylindrical_x_as_r_exploration.png",
        "title": "柱坐标视图一：r = R0 + x",
        "desc": "把原始 x 作为半径扰动，使用 r = R0 + x，theta 为原始 theta，高度轴为 y。默认 R0=100.0。该图包含 known traversable、frontier、已执行路径、当前状态、active target ring 和最终目标 ring。",
    },
    {
        "file": "cylindrical_y_as_r_exploration.png",
        "title": "柱坐标视图二：r = R0 + y",
        "desc": "把原始 y 作为半径扰动，使用 r = R0 + y，theta 为原始 theta，高度轴为 x。默认 R0=100.0。该图用于从另一种半径映射方式观察同一条探索路径。",
    },
    {
        "file": "cylindrical_x_as_r_walk.gif",
        "title": "柱坐标动画一：r = R0 + x",
        "desc": "r = R0 + x 的动态探索过程。Word 中插入的是动画中间帧预览；完整 GIF 展示 known/frontier、路径和当前点随探索推进的变化。",
    },
    {
        "file": "cylindrical_y_as_r_walk.gif",
        "title": "柱坐标动画二：r = R0 + y",
        "desc": "r = R0 + y 的动态探索过程。Word 中插入的是动画中间帧预览；完整 GIF 展示同一探索过程在另一种柱坐标半径定义下的形状。",
    },
]


DETAILED_GUIDE = {
    "simple_truncated_cone_with_ground.png": [
        "这张图只看真实 XYZ 地形，不涉及 theta。它用来说明实验地形的基本几何：平地、圆台侧坡、圆台顶部平台。",
        "它对应的是最早的单圆台版本，主要作用是帮助确认地形高度函数和可视化比例是否正常。",
    ],
    "traversability_ground_to_top.png": [
        "这张图把同一片地形展开成 x-y-theta 状态空间。横向两个轴仍是地面位置，竖向 theta 表示车辆朝向。",
        "绿色表示某个位置和朝向下坡面方向导数满足阈值，红色表示这个朝向下坡太陡或风险太高。",
        "重点不是单个 x-y 点能不能过，而是同一个 x-y 点在不同 theta 切片中可能有不同结果。",
    ],
    "traversability_ground_to_top_xyz.png": [
        "这张图把 x-y-theta 中规划出的路径重新投影回真实地形表面。",
        "如果状态空间路径合理，投影后的线应该沿着可接受坡向上平台，而不是在 XYZ 图里出现明显穿越或跳变。",
    ],
    "traversability_directional_derivative.gif": [
        "这个动画展示 theta 变化时，可通行区域如何随方向导数改变。",
        "它是理解 Risk(x,y,theta) 的关键图：地形本身没变，车辆朝向变了，沿车头方向看到的坡度就变了。",
    ],
    "two_frustum_terrain.png": [
        "这是当前双圆台实验的真实 XYZ 地形基准图。两个圆台分别作为起点平台和目标平台，中间平地提供连接区域。",
        "这张图不显示可通行体，也不显示 theta 约束，只用来检查地形几何、平台位置和后续路径投影的背景。",
    ],
    "two_frustum_xytheta_traversability.png": [
        "这是双圆台场景的核心状态空间图。每个体素对应一个 sr=(x,y,theta) 状态。",
        "绿色体素表示该位置和朝向下的方向坡度可接受，红色体素表示这个朝向下不可通行。",
        "蓝色路径不是普通 xy 最短线，而是 A* 在 x-y-theta 空间中找到的状态序列。程序里空间移动已经按当前 theta 使用 cos(theta), sin(theta)，所以 xy 位移方向和 theta 是绑定的。",
    ],
    "two_frustum_xyz_path_projection.png": [
        "这张图把上一张的蓝色 x-y-theta 路径投影回 XYZ 地形。",
        "它用于检查状态空间里的规划结果落到真实地形后是否仍然合理：路径应该从左平台出发，穿过中间区域，再到右平台，而不是直接穿坡或出现非物理跳跃。",
    ],
    "compare_xytheta_paths.png": [
        "这张图比较两种终点定义。红色路径要求最终 x、y、theta 都匹配；绿色路径只要求到目标 x-y，终点朝向可以自由。",
        "如果两条线差别不大，说明该场景下终点朝向约束对路径影响较弱；如果差别明显，说明到达同一点后的姿态要求会改变末端绕行或旋转。",
    ],
    "compare_xyz_paths.png": [
        "这是 compare_xytheta_paths.png 的 XYZ 投影版本。",
        "它帮助判断终点 theta 约束在真实地形上是否真的改变空间路线。有时 x-y-theta 中差异明显，但投影到地面后两条 xy 路径会很接近。",
    ],
    "exploration_xyz_path.png": [
        "这是探索式规划完成后的最终执行路径。算法不是一开始就拿到完整地图，而是边感知、边扩展 known 区域、边重规划。",
        "蓝线表示实际执行过的路径，因此它可能比全局已知地图下的一次性规划更曲折。",
    ],
    "exploration_known_map.png": [
        "这张图展示探索结束时 planner 已经知道的二维地图。灰色是未知，绿色是已知可通行，红色是已知不可通行，黄色是 frontier。",
        "它说明探索算法并不需要把整个地图都看完；只要已知区域已经能支持到达目标，探索就可以结束。",
    ],
    "exploration_walk.gif": [
        "这个 GIF 左侧是 known/frontier 地图逐步扩张，右侧是机器人在 XYZ 地形上的执行轨迹。",
        "重点看每次重规划后路径如何朝 frontier 或真实目标推进，以及已知区域如何围绕机器人扩展。",
    ],
    "exploration_xytheta_walk.gif": [
        "这个 GIF 把探索过程放回 x-y-theta 空间。蓝线是已执行状态轨迹，橙色点是当前状态，黄色点是 frontier columns。",
        "黑色竖线表示目标 x-y 上所有可能 theta 的目标集合，也就是只要求到达目标位置、不强制最终朝向。",
    ],
    "cylindrical_exploration_xyz_path.png": [
        "这是柱坐标实验副本中的 XYZ 路径检查图。它使用同一套探索结果，目的是确认柱坐标重映射没有改变原始地形上的路径含义。",
    ],
    "cylindrical_exploration_known_map.png": [
        "这是柱坐标实验副本对应的 known/frontier 地图。它应该和普通探索地图含义一致，因为探索本身仍在原始 x-y-theta 空间运行。",
    ],
    "cylindrical_exploration_walk.gif": [
        "这是柱坐标副本保留的普通探索动画，用来和后面的柱坐标视角动画对照。",
    ],
    "cylindrical_exploration_xytheta_walk.gif": [
        "这是柱坐标副本保留的原始 x-y-theta 动画。它提供参照系，方便确认柱坐标图只是显示方式改变，而不是规划状态本身改变。",
    ],
    "cylindrical_x_as_r_exploration.png": [
        "这张图把原始 x 映射成柱坐标半径 r=R0+x，原始 theta 映射成圆周角，高度轴使用原始 y。",
        "它不是新的物理地形，而是把 x-y-theta 状态空间弯成一个柱面，方便观察 theta 周期性和状态列的环形结构。",
    ],
    "cylindrical_y_as_r_exploration.png": [
        "这张图把原始 y 映射成柱坐标半径 r=R0+y，原始 theta 仍是圆周角，高度轴使用原始 x。",
        "它与上一张互为补充：一个强调 x 方向的半径变化，一个强调 y 方向的半径变化。",
    ],
    "cylindrical_x_as_r_walk.gif": [
        "这个 GIF 展示 r=R0+x 映射下的动态探索过程。重点看路径和 frontier columns 如何围绕 theta 方向展开。",
    ],
    "cylindrical_y_as_r_walk.gif": [
        "这个 GIF 展示 r=R0+y 映射下的动态探索过程。它用于从另一种半径定义观察同一条 x-y-theta 探索轨迹。",
    ],
}


def set_default_font(document: Document) -> None:
    styles = document.styles
    for style_name in ("Normal", "Title", "Heading 1", "Heading 2", "Heading 3"):
        if style_name in styles:
            set_style_font(styles[style_name], BODY_FONT, LATIN_FONT)
    styles["Normal"].font.size = Pt(10.5)


def set_style_font(style, east_asia_font: str, latin_font: str) -> None:
    style.font.name = latin_font
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), latin_font)
    rfonts.set(qn("w:hAnsi"), latin_font)
    rfonts.set(qn("w:eastAsia"), east_asia_font)
    rfonts.set(qn("w:cs"), latin_font)


def set_run_font(run, size: Pt | None = None) -> None:
    run.font.name = LATIN_FONT
    if size is not None:
        run.font.size = size
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), LATIN_FONT)
    rfonts.set(qn("w:hAnsi"), LATIN_FONT)
    rfonts.set(qn("w:eastAsia"), BODY_FONT)
    rfonts.set(qn("w:cs"), LATIN_FONT)


def set_paragraph_font(paragraph, size: Pt | None = None) -> None:
    for run in paragraph.runs:
        set_run_font(run, size)


def make_gif_preview(path: Path, preview_dir: Path) -> Path:
    preview_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as image:
        frame_count = getattr(image, "n_frames", 1)
        image.seek(max(0, frame_count // 2))
        frame = image.convert("RGBA")
        preview_path = preview_dir / f"{path.stem}_preview.png"
        frame.save(preview_path)
    return preview_path


def image_for_doc(path: Path, preview_dir: Path) -> Path:
    if path.suffix.lower() == ".gif":
        return make_gif_preview(path, preview_dir)
    return path


def add_figure(document: Document, index: int, root: Path, item: dict[str, str], preview_dir: Path) -> None:
    image_path = root / item["file"]
    heading = document.add_heading(f"{index}. {item['title']}", level=2)
    set_paragraph_font(heading, Pt(16))

    desc = document.add_paragraph(item["desc"])
    desc.alignment = WD_ALIGN_PARAGRAPH.LEFT
    set_paragraph_font(desc, Pt(10.5))

    guide = DETAILED_GUIDE.get(item["file"], [])
    if guide:
        guide_title = document.add_paragraph()
        guide_title.add_run("重点观察：").bold = True
        set_paragraph_font(guide_title, Pt(10.5))
        for point in guide:
            paragraph = document.add_paragraph(style=None)
            paragraph.paragraph_format.left_indent = Inches(0.2)
            paragraph.add_run("- ")
            paragraph.add_run(point)
            set_paragraph_font(paragraph, Pt(10.5))

    path_text = document.add_paragraph()
    path_text.add_run("文件：").bold = True
    path_text.add_run(str(image_path))
    set_paragraph_font(path_text, Pt(9.5))

    if not image_path.exists():
        missing = document.add_paragraph("文件不存在，未插入图片。")
        missing.runs[0].italic = True
        set_paragraph_font(missing, Pt(10.5))
        return

    doc_image = image_for_doc(image_path, preview_dir)
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    run.add_picture(str(doc_image), width=Inches(6.25))


def main() -> None:
    root = Path(__file__).resolve().parent
    preview_dir = root / PREVIEW_DIR
    document = Document()
    set_default_font(document)

    title = document.add_heading("Volcano Planning Figures Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_paragraph_font(title, Pt(20))

    intro = document.add_paragraph()
    intro.add_run("说明：").bold = True
    intro.add_run(
        "本文档汇总当前 volcano_3d_redraw 代码生成的主要 PNG/GIF 图。"
        "GIF 在 Word 中以中间帧预览插入，完整动画仍保存在同名 GIF 文件中。"
    )
    set_paragraph_font(intro, Pt(10.5))
    constraint_note = document.add_paragraph()
    constraint_note.add_run("关于运动约束：").bold = True
    constraint_note.add_run(
        "当前双圆台程序的 A* 已经使用 heading-aligned XY motion primitive，"
        "空间移动按当前 theta 通过 cos(theta), sin(theta) 推进，同时允许相邻 theta 状态原地旋转。"
        "因此重新生成图片不会出现明显的“约束前后”视觉差异；这次新增的约束说明主要体现在解释图和报告文字中，"
        "不是对双圆台规划器的数值逻辑重写。"
    )
    set_paragraph_font(constraint_note, Pt(10.5))
    generated_at = document.add_paragraph(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    set_paragraph_font(generated_at, Pt(9.5))
    project_dir = document.add_paragraph(f"项目目录：{root}")
    set_paragraph_font(project_dir, Pt(9.5))

    for index, item in enumerate(FIGURES, start=1):
        add_figure(document, index, root, item, preview_dir)

    output = root / OUTPUT
    document.save(output)
    print(output)


if __name__ == "__main__":
    main()
