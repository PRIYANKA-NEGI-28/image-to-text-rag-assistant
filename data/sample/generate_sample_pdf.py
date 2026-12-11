"""Generate a realistic scanned (image-only) multi-page PDF and sample page image.

Every page is rendered as a raster PNG using Pillow (with repeated headers,
footers, page numbers, extra whitespace, and minor duplicate lines) and then
embedded into a PDF via ReportLab so the resulting PDF has NO selectable text
layer and genuinely requires OCR.
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas


HEADER = "NOVATECH SYSTEMS INC.  —  ENGINEERING & SECURITY HANDBOOK (CONFIDENTIAL)"
FOOTER_TEMPLATE = "Copyright © 2026 NovaTech Systems Inc.  |  Internal Use Only  |  Page {page} of {total}"

PAGES_CONTENT = [
    {
        "title": "Section 1: Company Overview & Work Policy",
        "paragraphs": [
            "NovaTech Systems Inc. was founded in 2019 in Austin, Texas, and operates "
            "cloud-native observability software for enterprise engineering teams.",
            "Standard core working hours are 10:00 AM to 4:00 PM Central Time, Monday "
            "through Friday. Employees follow a hybrid work schedule requiring three "
            "in-office days per week (Tuesday, Wednesday, and Thursday).",
            "Full-time employees receive 22 days of paid annual leave per calendar year. "
            "Up to 5 unused leave days may be carried over into the first quarter of the "
            "following year. Sick leave is separate and provides 10 paid days annually.",
            "Full-time employees receive 22 days of paid annual leave per calendar year.",
        ],
    },
    {
        "title": "Section 2: Information Security & Access Control (Policy SEC-402)",
        "paragraphs": [
            "All production systems are governed by Policy SEC-402. Multi-Factor "
            "Authentication (MFA) using hardware FIDO2 security keys is mandatory for "
            "all engineering accounts and cloud consoles.",
            "Remote access to staging or production networks requires connecting through "
            "the WireGuard corporate gateway using profile code WG-PROD-88. Split-tunnel "
            "VPN configurations are strictly prohibited on managed laptops.",
            "API keys and service credentials must rotate every 90 days via VaultSync. "
            "Storing plaintext secrets in Git repositories triggers an automatic P1 "
            "security alert and immediate token revocation.",
        ],
    },
    {
        "title": "Section 3: Incident Response & SLA Commitments",
        "paragraphs": [
            "NovaTech classifies production outages into four severity tiers: P1 "
            "(Critical), P2 (High), P3 (Medium), and P4 (Low). For P1 incidents, the "
            "maximum initial acknowledgement time is 15 minutes, and the target "
            "resolution SLA is 4 hours.",
            "Every P1 and P2 incident requires a blameless post-mortem document filed in "
            "the Incident Tracker within 48 hours of service restoration. The on-call "
            "primary engineer is responsible for leading the root-cause analysis.",
            "On-call rotations last 7 consecutive days starting Monday at 09:00 UTC. "
            "Engineers receive a $450 weekly on-call stipend plus one compensatory "
            "recovery day after any shift with two or more overnight pages.",
        ],
    },
    {
        "title": "Section 4: Engineering Deployment & Release Process",
        "paragraphs": [
            "Production deployments use automated blue-green rollouts managed by "
            "DeployGrid v4.2. Every pull request must pass unit tests, static analysis, "
            "and receive at least two approvals from code owners before merging to main.",
            "Canary releases route 5 percent of live traffic to the new build for 30 "
            "minutes. If HTTP 5xx error rates exceed 0.5 percent or p99 latency rises "
            "above 250 milliseconds, DeployGrid triggers an automatic rollback.",
            "Production change freezes apply every Friday after 14:00 Central Time and "
            "during the final week of December unless an emergency waiver code "
            "CHG-EMG-09 is signed by the VP of Engineering.",
            "Production change freezes apply every Friday after 14:00 Central Time and "
            "during the final week of December unless an emergency waiver code "
            "CHG-EMG-09 is signed by the VP of Engineering.",
        ],
    },
    {
        "title": "Section 5: Data Retention, Privacy & Backups",
        "paragraphs": [
            "Customer telemetry logs are retained in hot storage for 30 days and in "
            "encrypted cold archival storage for 365 days before automated deletion. "
            "Audit logs for authentication events are retained for 7 years to satisfy "
            "SOC 2 Type II compliance.",
            "All databases are encrypted at rest with AES-256-GCM and in transit with "
            "TLS 1.3. Automated incremental backups run every 6 hours, and full cross-"
            "region snapshots are replicated nightly to the us-west-2 disaster recovery "
            "vault.",
            "The Recovery Point Objective (RPO) for tier-one customer databases is 15 "
            "minutes, and the Recovery Time Objective (RTO) is 60 minutes. Disaster "
            "recovery failover drills are executed quarterly.",
        ],
    },
    {
        "title": "Section 6: Equipment, Learning Budget & Expense Policy",
        "paragraphs": [
            "Each new engineer receives a one-time $1,200 home office setup stipend "
            "during their first 90 days of employment. Laptops are refreshed every "
            "36 months through IT Asset Management.",
            "NovaTech provides an annual Learning and Development budget of $2,500 per "
            "employee for technical conferences, certifications, books, and online "
            "courses. Requests above $750 require manager pre-approval in Expensify.",
            "Business travel meals are reimbursed up to $75 per day with itemized "
            "receipts submitted within 14 calendar days of trip completion. Alcohol "
            "purchases and personal entertainment are non-reimbursable.",
        ],
    },
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        trial = " ".join(current + [word])
        bbox = draw.textbbox((0, 0), trial, font=font)
        if bbox[2] - bbox[0] <= max_width or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))
    return lines


def render_page_image(page_num: int, total_pages: int, content: dict, out_png: Path) -> Path:
    width, height = 1650, 2135  # ~200 DPI letter size
    img = Image.new("RGB", (width, height), color=(252, 252, 250))
    draw = ImageDraw.Draw(img)

    header_font = _load_font(24)
    title_font = _load_font(38, bold=True)
    body_font = _load_font(30)
    footer_font = _load_font(22)

    margin_x = 130
    max_text_width = width - 2 * margin_x

    # Header
    draw.text((margin_x, 80), HEADER, fill=(90, 90, 90), font=header_font)
    draw.line([(margin_x, 125), (width - margin_x, 125)], fill=(180, 180, 180), width=2)

    # Title
    y = 185
    for line in _wrap_text(draw, content["title"], title_font, max_text_width):
        draw.text((margin_x, y), line, fill=(20, 20, 20), font=title_font)
        y += 52

    y += 35

    # Body paragraphs (intentionally add extra whitespace in a couple places for Step 2 cleaning)
    for idx, para in enumerate(content["paragraphs"]):
        if idx == 1:
            para = para.replace(". ", ".   ")
        for line in _wrap_text(draw, para, body_font, max_text_width):
            draw.text((margin_x, y), line, fill=(30, 30, 30), font=body_font)
            y += 46
        y += 42

    # Standalone page number and footer
    draw.line([(margin_x, height - 165), (width - margin_x, height - 165)], fill=(180, 180, 180), width=2)
    footer_text = FOOTER_TEMPLATE.format(page=page_num, total=total_pages)
    draw.text((margin_x, height - 140), footer_text, fill=(90, 90, 90), font=footer_font)
    draw.text((width // 2 - 20, height - 95), f"- {page_num} -", fill=(100, 100, 100), font=footer_font)

    img.save(out_png, format="PNG")
    return out_png


def generate_sample_documents(output_dir: Path | None = None) -> tuple[Path, Path]:
    out_dir = output_dir or Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(PAGES_CONTENT)
    png_paths: list[Path] = []
    for idx, page_content in enumerate(PAGES_CONTENT, start=1):
        png_path = out_dir / f"_tmp_page_{idx:02d}.png"
        render_page_image(idx, total, page_content, png_path)
        png_paths.append(png_path)

    # Save a copy of page 1 as a standalone scanned image example
    sample_png = out_dir / "sample_page_01.png"
    Image.open(png_paths[0]).save(sample_png)

    # Assemble raster images into an image-only scanned PDF (zero selectable text)
    pdf_path = out_dir / "novatech_handbook_scanned.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    page_w, page_h = letter
    for png_path in png_paths:
        c.drawImage(str(png_path), 0, 0, width=page_w, height=page_h)
        c.showPage()
    c.save()

    # Clean up temporary intermediate PNGs
    for png_path in png_paths:
        png_path.unlink(missing_ok=True)

    return pdf_path, sample_png


if __name__ == "__main__":
    pdf, img = generate_sample_documents()
    print(f"Generated scanned PDF: {pdf}")
    print(f"Generated sample page image: {img}")
