"""Draw the Word report's connected process and artifact boxes."""

import re

from PIL import Image, ImageDraw, ImageFont

WIDTH = 1840
INK = "#152D3B"
MUTED = "#3B4F5B"
LINE = "#486775"
ACCENT = "#006963"


def _font(font_path, size, bold=False):
    face = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(font_path / f"NotoSansSC-{face}.ttf"), size)


def _wrap(draw, content, font, width):
    lines = []
    for paragraph in content.split("<br>"):
        line = ""
        tokens = []
        opening = ""
        for token in re.findall(r"[^\S\n]+|[A-Za-z0-9][A-Za-z0-9_%/.,×+−-]*|.", paragraph):
            if token in "（《〈【「『〔“‘(":
                opening += token
            elif token in "，。！？、：；）》〉】」』〕”’)" and tokens:
                tokens[-1] = tokens[-1].rstrip() + token
            else:
                tokens.append(opening + token)
                opening = ""
        if opening:
            tokens.append(opening)
        for unit in tokens:
            units = (unit,) if draw.textlength(unit, font=font) <= width else unit
            for piece in units:
                if line and draw.textlength(line + piece, font=font) > width:
                    lines.append(line.rstrip())
                    line = ""
                line += piece if line else piece.lstrip()
        if line:
            lines.append(line)
    return lines


def _arrow(draw, base, tip):
    draw.line((base, tip), fill=LINE, width=5)
    x, y = tip
    if base[0] == x:
        sign = 1 if y > base[1] else -1
        wings = [(x - 10, y - sign * 15), (x + 10, y - sign * 15)]
    else:
        sign = 1 if x > base[0] else -1
        wings = [(x - sign * 15, y - 10), (x - sign * 15, y + 10)]
    draw.polygon([tip, *wings], fill=LINE)


def draw_overview(rows, stages, font_path):
    """Show a phase-level main line and branch to the experiments in each phase."""
    if sum(count for _, count in stages) != len(rows) or any(count < 1 for _, count in stages):
        raise ValueError("首页各阶段必须覆盖全部研究步骤")
    margin, gap = 9, 38
    column = (WIDTH - 2 * margin - (len(stages) - 1) * gap) // len(stages)
    stage_height, first = 76, 116
    inset, head, lane, box_gap = 34, 46, 48, 15
    box_height = head + 3 * lane + 5
    height = first + max(count * (box_height + box_gap) for _, count in stages)
    image = Image.new("RGB", (WIDTH, height), "white")
    draw = ImageDraw.Draw(image)
    stage_font = _font(font_path, 41, bold=True)
    title_font = _font(font_path, 34, bold=True)
    body_font = _font(font_path, 32)
    small_font = _font(font_path, 27)
    label_font = _font(font_path, 28, bold=True)
    row_iter = iter(enumerate(rows, 1))

    for index, (label, count) in enumerate(stages):
        x = margin + index * (column + gap)
        stage_end = x + column
        if index < len(stages) - 1:
            _arrow(draw, (stage_end + 4, 46), (stage_end + gap - 5, 46))
        draw.rectangle((x, margin, stage_end, margin + stage_height), fill="#EAF1F4", outline=LINE, width=4)
        if draw.textlength(label, font=stage_font) > column - 20:
            raise ValueError(f"首页阶段标题超出方框 {label}")
        draw.text((x + column // 2, 47), label, font=stage_font, fill=INK, anchor="mm")

        branch = x + 12
        branch_end = first + (count - 1) * (box_height + box_gap) + box_height // 2
        draw.line((branch, margin + stage_height, branch, branch_end), fill=LINE, width=4)
        for slot in range(count):
            number, (step, question, trial, finding, _) = next(row_iter)
            y = first + slot * (box_height + box_gap)
            left = x + inset
            _arrow(draw, (branch, y + box_height // 2), (left - 2, y + box_height // 2))
            draw.rectangle((left, y, stage_end, y + box_height), fill="white", outline=LINE, width=3)
            draw.line((left, y + head, stage_end, y + head), fill=LINE, width=2)
            draw.text((left + 12, y + 24), f"{number:02d}  {step}", font=title_font, fill=INK, anchor="lm")
            for offset, (key, value) in enumerate((("问", question), ("验", trial), ("得", finding))):
                top = y + head + 7 + offset * lane
                width = stage_end - left - 52
                lines = _wrap(draw, value, body_font, width)
                selected = body_font
                if len(lines) > 1:
                    selected = small_font
                    lines = _wrap(draw, value, selected, width)
                if len(lines) > 2:
                    raise ValueError(f"首页节点文字超出方框 {step} / {value}")
                draw.text((left + 11, top + 17), key, font=label_font, fill=ACCENT, anchor="lm")
                for line_index, line in enumerate(lines):
                    offset_y = 17 if len(lines) == 1 else 4 + line_index * 26
                    draw.text((left + 45, top + offset_y), line, font=selected, fill=MUTED, anchor="lm")
    return image
