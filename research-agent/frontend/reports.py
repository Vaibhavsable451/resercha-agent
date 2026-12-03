from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def build_markdown_report(result: dict[str, object]) -> str:
    lines = [
        "# Research report",
        "",
        f"**Question:** {result.get('question', '')}",
        "",
        str(result.get("answer", "")),
        "",
        "## Sources",
    ]
    sources = result.get("sources", [])
    if isinstance(sources, list) and sources:
        lines.extend(f"- {source}" for source in sources)
    else:
        lines.append("- No web source links were returned.")

    tools = result.get("tools_used", [])
    if isinstance(tools, list) and tools:
        lines.extend(["", "## Tools used", ", ".join(str(tool) for tool in tools)])
    return "\n".join(lines).strip() + "\n"


def build_pdf_report(result: dict[str, object]) -> bytes:
    buffer = BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title="Research report",
    )
    styles = getSampleStyleSheet()
    styles["Title"].textColor = colors.HexColor("#4058c8")
    answer_style = styles["BodyText"]
    answer_style.leading = 15
    story = [
        Paragraph("Research report", styles["Title"]),
        Spacer(1, 8),
        Paragraph(
            f"<b>Question:</b> {escape(str(result.get('question', '')))}",
            styles["BodyText"],
        ),
        Spacer(1, 12),
    ]
    answer = escape(str(result.get("answer", ""))).replace("\n", "<br/>")
    story.append(Paragraph(answer, answer_style))
    story.extend([Spacer(1, 14), Paragraph("Sources", styles["Heading2"])])
    sources = result.get("sources", [])
    if isinstance(sources, list) and sources:
        story.extend(
            Paragraph(escape(str(source)), styles["BodyText"])
            for source in sources
        )
    else:
        story.append(Paragraph("No web source links were returned.", answer_style))
    tools = result.get("tools_used", [])
    if isinstance(tools, list) and tools:
        story.extend(
            [
                Spacer(1, 12),
                Paragraph("Tools used", styles["Heading2"]),
                Paragraph(escape(", ".join(str(tool) for tool in tools)), answer_style),
            ]
        )
    document.build(story)
    return buffer.getvalue()
