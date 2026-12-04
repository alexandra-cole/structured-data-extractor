"""Regenerate the sample PDFs in samples/ (requires: uv add --dev reportlab).

    uv run python scripts/make_samples.py
"""

from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parent.parent / "samples"


def golden() -> None:
    c = canvas.Canvas(str(OUT / "invoice_golden.pdf"), pagesize=LETTER)
    y = 740
    for line in [
        ("Helvetica-Bold", 16, "Acme Office Supply Co."),
        ("Helvetica", 10, "INVOICE"),
        ("Helvetica", 10, "Invoice Number: INV-2024-0042"),
        ("Helvetica", 10, "Invoice Date: 2024-09-15"),
        ("Helvetica", 10, "Currency: USD"),
        ("Helvetica", 10, ""),
        ("Helvetica-Bold", 10, "Description | Qty | Unit Price | Line Total"),
        ("Helvetica", 10, "A4 Copy Paper (box) | 20 | 6.50 | 130.00"),
        ("Helvetica", 10, "Laser Toner Cartridge | 2 | 89.99 | 179.98"),
        ("Helvetica", 10, ""),
        ("Helvetica", 10, "Subtotal: 309.98"),
        ("Helvetica", 10, "Tax (10%): 31.00"),
        ("Helvetica-Bold", 10, "Total Due: 340.98 USD"),
    ]:
        c.setFont(line[0], line[1])
        c.drawString(72, y, line[2])
        y -= 18
    c.save()


def messy() -> None:
    c = canvas.Canvas(str(OUT / "invoice_messy.pdf"), pagesize=LETTER)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(72, 740, "NORTHWIND LOGISTICS & SUPPLY, LLC")
    c.setFont("Helvetica", 8)
    c.drawString(72, 726, "1420 Harbor View Blvd, Suite 300  ·  Seattle WA 98101  ·  ap@northwind-example.com")
    c.setFont("Helvetica-Oblique", 9)
    c.drawRightString(540, 760, "page 1 of 1 -- REPRINT -- scanned copy")

    c.setFont("Helvetica", 10)
    c.drawString(72, 700, "Bill To:")
    for i, ln in enumerate(["Cascade Health Partners", "Attn: Accounts Payable", "88 Pine St.", "Floor 4", "Tacoma, WA 98402"]):
        c.drawString(90, 686 - i * 13, ln)

    c.drawString(340, 700, "Invoice No.:   inv-2024/0917")
    c.drawString(340, 686, "Dated: 12th of Oct, 2024")
    c.drawString(340, 672, "PO Ref: PO-55-A (see attached)")
    c.drawString(340, 658, "Terms: Net 30")

    c.setFont("Helvetica-Bold", 9)
    y = 600
    c.drawString(72, y, "ITEM / DESCRIPTION")
    c.drawString(330, y, "QTY")
    c.drawString(380, y, "RATE")
    c.drawString(470, y, "AMOUNT")
    c.setFont("Helvetica", 9)
    rows = [
        ("Industrial Barcode Scanner", "(Model ZX-200, w/ USB cradle)", "5", "$249.90", "$1,249.50"),
        ("Thermal Label Rolls 4x6", "(case of 12)", "10", "$38.75", "$387.50"),
        ("On-site Installation & Config", "(hours, tech: R. Ames)", "2", "$85.00", "$170.00"),
    ]
    y -= 18
    for desc, sub, qty, rate, amt in rows:
        c.drawString(72, y, desc)
        c.setFont("Helvetica-Oblique", 8)
        c.drawString(80, y - 11, sub)
        c.setFont("Helvetica", 9)
        c.drawString(335, y, qty)
        c.drawString(380, y, rate)
        c.drawString(470, y, amt)
        y -= 32

    c.setFont("Helvetica", 9)
    c.drawString(330, y - 4, "Sub-Total ............ $1,807.00")
    c.drawString(330, y - 18, "WA Sales Tax 8.25% .... $149.08")
    c.setFont("Helvetica-Bold", 10)
    c.drawString(330, y - 36, "AMOUNT DUE (USD)  $1,956.08")

    c.setFont("Helvetica-Oblique", 8)
    c.drawString(72, y - 70, "Previous balance $412.00 was paid on 09/28/2024 - thank you!")
    c.drawString(72, y - 82, "2% early-payment discount available if paid within 10 days (not applied above).")
    c.drawString(72, y - 94, "Questions? Call (206) 555-0143. Remit to: Northwind Logistics, PO Box 7781, Seattle WA.")
    c.save()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    golden()
    messy()
    print("wrote", *sorted(p.name for p in OUT.glob("*.pdf")))
