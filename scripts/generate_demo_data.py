"""Generate clean, reproducible synthetic datasets for Demo 1 (HR) and Demo 2 (Procurement)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple

import pymupdf

ROOT = Path(__file__).resolve().parent.parent


def _write_pdf(output_path: Path, title: str, pages: List[List[Tuple[str, str]]]) -> None:
    """Create a multi-page searchable PDF with clean headings and paragraphs via PyMuPDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        for page_idx, sections in enumerate(pages, start=1):
            page = doc.new_page(width=595, height=842)
            y = 55
            page.insert_text((50, y), title, fontsize=15, fontname="helv")
            y += 18
            page.insert_text(
                (50, y),
                f"Document: {output_path.name} | Page {page_idx}",
                fontsize=9,
                fontname="helv",
            )
            y += 26
            for heading, body in sections:
                page.insert_text((50, y), heading, fontsize=11, fontname="helv")
                y += 16
                rect = pymupdf.Rect(50, y, 545, 790)
                rc = page.insert_textbox(
                    rect,
                    body,
                    fontsize=10,
                    fontname="helv",
                    lineheight=1.35,
                )
                # Estimate consumed vertical space from line count
                approx_lines = max(2, (len(body) // 80) + body.count("\n") + 2)
                y += approx_lines * 14 + 12
                if y > 740:
                    break
        doc.save(str(output_path))
    finally:
        doc.close()


def generate_demo1_hr() -> Path:
    out_dir = ROOT / "data" / "demo1_hr"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "brief.txt").write_text(
        "I need an HR policy assistant for shore-based staff at Meridian Maritime Services "
        "that answers questions about annual leave, sick leave, parental leave, hybrid remote work, "
        "travel and meal expense reimbursements, benefits enrollment, and workplace conduct strictly "
        "based on our HR policy documents. Do not provide personal salary figures, stock options, or legal advice.\n",
        encoding="utf-8",
    )

    _write_pdf(
        out_dir / "leave_and_attendance_policy.pdf",
        "Meridian Maritime Services - Shore Staff Leave & Attendance Policy",
        pages=[
            [
                (
                    "1. Annual Leave Entitlement and Accrual",
                    "Full-time shore-based employees accrue 22 paid annual leave days per calendar year "
                    "(1.83 days per month). Unused annual leave up to a maximum of 5 days may be carried over "
                    "into the next calendar year and must be used before March 31. Leave requests exceeding "
                    "3 consecutive working days must be submitted in the HR Portal at least 5 working days in advance "
                    "for line-manager approval.",
                ),
                (
                    "2. Sick Leave and Medical Certificates",
                    "Shore staff receive 12 paid sick leave days per calendar year. Employees must notify their "
                    "manager before 09:30 local time on the first day of absence. Any sick leave lasting more than "
                    "2 consecutive working days requires an uploaded medical certificate from a licensed physician "
                    "within 48 hours of returning to work.",
                ),
            ],
            [
                (
                    "3. Parental Leave and Probation Eligibility",
                    "After completing the mandatory 90-day initial probation period, eligible shore employees "
                    "qualify for paid parental leave: 16 weeks for the primary caregiver and 4 weeks for the "
                    "secondary caregiver. Parental leave must be scheduled at least 30 days before the expected "
                    "birth or adoption date.",
                ),
                (
                    "4. Public Holidays and Bereavement Leave",
                    "Meridian Maritime Services observes 11 paid company public holidays annually per regional "
                    "office calendar. Employees are granted up to 5 paid bereavement leave days for an immediate "
                    "family member. Business meal reimbursements cannot be claimed on personal annual leave days.",
                ),
            ],
        ],
    )

    _write_pdf(
        out_dir / "remote_work_and_expenses_policy.pdf",
        "Meridian Maritime Services - Hybrid Remote Work & Business Expenses Policy",
        pages=[
            [
                (
                    "1. Hybrid Remote Work Rules",
                    "Eligible shore-based roles may work remotely up to 2 days per week after successfully "
                    "completing the 90-day probation period. Core collaboration hours for all hybrid staff "
                    "are 10:00 to 15:00 office local time. Every new permanent shore employee is eligible for a "
                    "one-time $500 home-office ergonomic equipment stipend upon manager approval.",
                ),
                (
                    "2. Travel Class and Booking Guidelines",
                    "All business flights under 6 hours duration must be booked in economy class through the "
                    "corporate travel desk. Flights of 6 hours or longer may be booked in premium economy, or "
                    "business class only with prior written VP approval. Hotel bookings are capped at $220 per night "
                    "for domestic travel and $280 per night for international hubs.",
                ),
            ],
            [
                (
                    "3. Meal Reimbursement Caps and Receipt Deadlines",
                    "Daily meal reimbursement caps are $75 per day for domestic business travel and $110 per day "
                    "for international travel. Alcohol is excluded from standard meal claims. Itemized receipts "
                    "must be submitted in the expense portal within 14 calendar days of trip completion; late "
                    "claims beyond 30 days require Finance Director sign-off. Meal expenses cannot be claimed on "
                    "personal annual leave days.",
                ),
            ],
        ],
    )

    _write_pdf(
        out_dir / "code_of_conduct_and_benefits.pdf",
        "Meridian Maritime Services - Code of Conduct & Shore Benefits Guide",
        pages=[
            [
                (
                    "1. Gifts, Hospitality, and Conflicts of Interest",
                    "Employees must never solicit gifts from vendors or charterers. Any unsolicited gift or "
                    "hospitality valued above $50 USD must be declined or logged in the Compliance Register within "
                    "5 business days. Cash or cash-equivalent gift cards of any value are strictly prohibited.",
                ),
                (
                    "2. IT Acceptable Use and Security",
                    "Company laptops must use full-disk encryption and multi-factor authentication. Connecting "
                    "unapproved personal USB storage devices to corporate endpoints is prohibited. Employees working "
                    "remotely on public Wi-Fi must keep the corporate VPN active at all times.",
                ),
            ],
            [
                (
                    "3. Learning & Development Budget and Health Insurance",
                    "After completing the 90-day probation period, full-time shore staff receive an annual "
                    "$1,500 Learning & Development (L&D) allowance for job-relevant courses or certifications "
                    "with line-manager sign-off. Health insurance enrollment must be completed within 30 days of "
                    "joining or during the annual open enrollment window in November.",
                ),
            ],
        ],
    )
    return out_dir


def generate_demo2_procurement() -> Path:
    out_dir = ROOT / "data" / "demo2_procurement"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "brief.txt").write_text(
        "I need a ship-spares procurement assistant for Nautilus Fleet Procurement engineers and buyers. "
        "It must look up spare parts, unit prices, stock quantities, compatible engines, reorder levels, "
        "and lead times from our spares catalogue CSV, combine that with approved supplier payment terms, "
        "warranties, incoterms, and emergency V-Stop ordering thresholds from supplier PDFs, and calculate "
        "order totals, quantities, or expedited surcharges accurately.\n",
        encoding="utf-8",
    )

    rows = [
        ["SP-1001", "Cylinder Head Gasket Kit", "Engine", "Main Propulsion", "MAN B&W 6S50MC", "420.00", "14", "6", "7", "SUP-01", "Rotterdam Hub"],
        ["SP-1002", "Fuel Injector Assembly", "Fuel System", "Main Propulsion", "Wartsila 8L46F", "1180.00", "5", "4", "10", "SUP-02", "Piraeus Depot"],
        ["SP-1003", "Lube Oil Duplex Filter Element", "Filtration", "Lubrication", "MAN B&W 6S50MC", "95.50", "42", "15", "5", "SUP-01", "Rotterdam Hub"],
        ["SP-1004", "Seawater Cooling Pump Impeller", "Cooling", "Auxiliary Cooling", "Yanmar 6EY22LW", "310.00", "9", "5", "6", "SUP-03", "Singapore Hub"],
        ["SP-1005", "Turbocharger Bearing & Seal Kit", "Turbocharging", "Exhaust & Air", "ABB TPL77-B", "2450.00", "2", "3", "14", "SUP-01", "Rotterdam Hub"],
        ["SP-1006", "Piston Ring Set (1 Cyl)", "Engine", "Main Propulsion", "Wartsila 8L46F", "640.00", "18", "8", "9", "SUP-02", "Piraeus Depot"],
        ["SP-1007", "High-Pressure Fuel Pipe", "Fuel System", "Main Propulsion", "MAN B&W 6S50MC", "530.00", "7", "4", "8", "SUP-01", "Rotterdam Hub"],
        ["SP-1008", "Bilge High-Level Float Switch", "Safety", "Bilge & Ballast", "Universal Marine", "145.00", "24", "10", "4", "SUP-03", "Singapore Hub"],
        ["SP-1009", "X-Band Radar Magnetron", "Navigation", "Bridge Electronics", "Furuno FAR-2827", "1890.00", "3", "2", "12", "SUP-03", "Singapore Hub"],
        ["SP-1010", "Exhaust Valve Spindle", "Engine", "Main Propulsion", "MAN B&W 6S50MC", "1620.00", "4", "4", "11", "SUP-02", "Piraeus Depot"],
        ["SP-1011", "Starting Air Compressor Valve", "Pneumatics", "Starting Air", "Sperre HL2/77", "275.00", "11", "5", "6", "SUP-01", "Rotterdam Hub"],
        ["SP-1012", "Freshwater Plate Heat Exchanger Gasket", "Cooling", "Jacket Cooling", "Alfa Laval M10", "68.00", "60", "20", "5", "SUP-01", "Rotterdam Hub"],
        ["SP-1013", "Ballast Butterfly Valve DN150", "Valves", "Bilge & Ballast", "Universal Marine", "490.00", "6", "4", "7", "SUP-03", "Singapore Hub"],
        ["SP-1014", "Main Bearing Shell Pair", "Engine", "Main Propulsion", "Wartsila 8L46F", "980.00", "8", "4", "10", "SUP-02", "Piraeus Depot"],
        ["SP-1015", "Oily Water Separator Coalescer", "Environmental", "Bilge Treatment", "RWO SKIT/S-DEB", "360.00", "10", "6", "6", "SUP-03", "Singapore Hub"],
        ["SP-1016", "Governor Actuator Control Unit", "Controls", "Main Propulsion", "Woodward PGA-200", "3150.00", "1", "2", "18", "SUP-02", "Piraeus Depot"],
        ["SP-1017", "Boiler Flame Scanner Sensor", "Steam", "Auxiliary Boiler", "Aalborg OS-120", "415.00", "7", "4", "7", "SUP-01", "Rotterdam Hub"],
        ["SP-1018", "EPIRB Lithium Battery Pack", "Safety", "GMDSS Lifesaving", "Jotron Tron 60S", "295.00", "12", "6", "9", "SUP-03", "Singapore Hub"],
    ]
    csv_path = out_dir / "spares_catalogue.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "part_id", "part_name", "category", "vessel_system",
            "compatible_engine", "unit_price_usd", "stock_qty",
            "reorder_level", "lead_time_days", "supplier_id", "warehouse_location",
        ])
        writer.writerows(rows)

    _write_pdf(
        out_dir / "supplier_master_terms.pdf",
        "Nautilus Fleet Procurement - Approved Supplier Master Terms",
        pages=[
            [
                (
                    "1. Approved Supplier Directory and Commercial Terms",
                    "SUP-01 Nordic Marine Spares AS (Rotterdam): Payment terms Net 30 days, Incoterm CIF Rotterdam, "
                    "minimum order value $500 USD, OEM parts warranty 12 months from installation or 18 months from "
                    "delivery.\n"
                    "SUP-02 Aegean Propulsion Parts Ltd (Piraeus): Payment terms Net 45 days, Incoterm FOB Piraeus, "
                    "minimum order value $750 USD, OEM warranty 12 months and aftermarket warranty 6 months.\n"
                    "SUP-03 Pacific Valve & Pump Co (Singapore): Payment terms Net 15 days, Incoterm EXW Singapore, "
                    "minimum order value $300 USD, standard warranty 9 months from dispatch.",
                ),
            ],
            [
                (
                    "2. Non-Conforming Goods and Warranty Claims",
                    "Inspecting engineers must report visible transit damage or wrong part numbers within 10 calendar "
                    "days of port delivery using a Non-Conformance Report (NCR). Approved suppliers must issue a "
                    "replacement or credit note within 14 business days for validated warranty defects. Suppliers "
                    "accepting V-Stop emergency orders must confirm dispatch within 6 hours.",
                ),
            ],
        ],
    )

    _write_pdf(
        out_dir / "emergency_procurement_sop.pdf",
        "Nautilus Fleet Procurement - Emergency V-Stop Procurement SOP",
        pages=[
            [
                (
                    "1. V-Stop (Vessel-Immobilized) Approval Thresholds",
                    "When a critical spare falls below reorder level or causes a Vessel-Immobilized (V-Stop) "
                    "condition, accelerated approval limits apply:\n"
                    "- Up to $2,500 USD total order value: Joint approval by Chief Engineer and Fleet Buyer.\n"
                    "- $2,501 to $15,000 USD total order value: Requires Technical Superintendent sign-off.\n"
                    "- Above $15,000 USD total order value: Requires Fleet Director written authorization.",
                ),
            ],
            [
                (
                    "2. Expedited Air-Freight Surcharge and Customs Compliance",
                    "V-Stop air-freight orders incur an expedited handling and courier surcharge of +18% on the "
                    "base parts order total (formula: base_total * 1.18). All international air-freight shipments "
                    "must include the 8-digit HS customs code on the commercial invoice. Dangerous goods "
                    "declarations (IATA DGR) are mandatory for lithium battery packs (such as SP-1018) and chemical "
                    "fuel additives prior to airline acceptance.",
                ),
            ],
        ],
    )
    return out_dir


def main() -> None:
    d1 = generate_demo1_hr()
    d2 = generate_demo2_procurement()
    print(f"Generated Demo 1 dataset in: {d1}")
    print(f"Generated Demo 2 dataset in: {d2}")


if __name__ == "__main__":
    main()
