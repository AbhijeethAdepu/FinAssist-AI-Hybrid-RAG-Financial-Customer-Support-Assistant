import re

def normalize_cell(value) -> str:
    """Normalize an individual extracted table cell."""
    from app.ingestion.cleaner import clean_text

    text = clean_text(str(value or ""))
    return " ".join(text.split())

     

def recognize_table(rows: list[list]) -> dict:
    """
    Identify a table using its header or a known row identifier.
    """

    if not rows:
        return {
            "table_type": "unknown",
            "headers": None,
            "is_continuation": False,
        }

    normalized_rows = [
        [normalize_cell(cell) for cell in row]
        for row in rows
    ]

    first_row = normalized_rows[0]

    # First, look for an exact header match.
    for table_type, schema in TABLE_SCHEMAS.items():
        if first_row == schema["headers"]:
            return {
                "table_type": table_type,
                "headers": schema["headers"],
                "is_continuation": False,
            }

    # Otherwise, check whether the first row is a known data row.
    for table_type, schema in TABLE_SCHEMAS.items():
        pattern = schema["identifier_pattern"]
        column = schema["identifier_column"]

        if pattern is None or column is None:
            continue

        if len(first_row) <= column:
            continue

        if re.fullmatch(pattern, first_row[column]):
            return {
                "table_type": table_type,
                "headers": schema["headers"],
                "is_continuation": True,
            }

    return {
        "table_type": "unknown",
        "headers": None,
        "is_continuation": False,
    }

TABLE_SCHEMAS = {

    "fd_interest_rates": {
    "headers": [
        "Tenure Bucket",
        "Regular Customer Rate (p.a.)",
        "Senior Citizen Rate (60+ yrs)",
        "Compounding Frequency",
    ],
    "identifier_column": None,
    "identifier_pattern": None,
},


     "investment_options": {
    "headers": [
        "Asset Class",
        "Min Investment",
        "Liquidity TAT",
        "Risk Category",
        "Custody Partner",
    ],
    "identifier_column": None,
    "identifier_pattern": None,
},

    "payment_sla": {
    "headers": [
        "Transaction Scenario",
        "Regulatory SLA",
        "FinBase Standard SLA",
        "Customer Compensation if Delayed",
    ],
    "identifier_column": None,
    "identifier_pattern": None,
},


     "credit_card_fee_schedule": {
    "headers": [
        "Fee Item",
        "FinBase Neo",
        "FinBase Luxe",
        "FinBase Metal",
    ],
    "identifier_column": None,
    "identifier_pattern": None,
},


    "savings_interest_rates": {
    "headers": [
        "Daily Balance Slab",
        "Annual Interest Rate (p.a.)",
        "Calculation Basis",
    ],
    "identifier_column": None,
    "identifier_pattern": None,
},



     "personal_loan_slabs": {
    "headers": [
        "Loan Slab Code",
        "Minimum Amount",
        "Maximum Amount",
        "Permitted Tenures (Months)",
        "Target Segment",
    ],
    "identifier_column": 0,
    "identifier_pattern": r"PL-[A-Z]+",
},


     "personal_loan_metrics": {
    "headers": [
        "Metric Code",
        "Parameter Name",
        "Tolerance Level",
        "Escalation Trigger",
        "Remediation Time",
    ],
    "identifier_column": 0,
    "identifier_pattern": r"MET-PL-\d{3,4}",
},



     "personal_loan_fees": {
    "headers": [
        "Fee Category",
        "Standard Charge",
        "Tax Applicability",
        "Waiver Condition",
    ],
    "identifier_column": None,
    "identifier_pattern": None,
},


    "payment_error_codes": {
        "headers": [
            "Protocol ID",
            "Response Code",
            "System Meaning",
            "Customer Message",
            "Action",
        ],
        "identifier_column": 0,
        "identifier_pattern": r"PAY-ERR-\d{3,4}",
    },

    "credit_card_security_rules": {
        "headers": [
            "Rule ID",
            "Category",
            "Parameter Check",
            "Standard Limit",
            "Risk Action",
        ],
        "identifier_column": 0,
        "identifier_pattern": r"CC-SEC-\d{3,4}",
    },

    "savings_operational_limits": {
        "headers": [
            "Standard Code",
            "Service Type",
            "Daily Limit",
            "Monthly Cap",
            "Fee Beyond Limit",
        ],
        "identifier_column": 0,
        "identifier_pattern": r"SAV-OPS-\d{3,4}",
    },

    "security_standards": {
        "headers": [
            "Security Layer",
            "Standard Implemented",
            "Frequency",
            "Audit Body",
            "Certification",
        ],
        "identifier_column": 0,
        "identifier_pattern": None,
        "continuation_first_column_values": [
            "Data at Rest",
            "Data in Transit",
            "Mobile App VAPT",
            "Database Access",
        ],
    },

    "savings_banking_charges": {
        "headers": [
            "Banking Service",
            "Standard Charge",
            "Notes",
        ],
        "identifier_column": None,
        "identifier_pattern": None,
        "continuation_first_column_values": [
    "Minimum Average Balance (MAB) Non-maintenance",
    "Virtual Platinum Debit Card",
    "Physical Debit Card Issuance",
    "Physical Debit Card Annual Fee",
    "Free ATM Withdrawals (Partner)",
    "Subsequent ATM Withdrawals",
    "ATM Balance Inquiry beyond free quota",
    "UPI & IMPS Outward Transfers",
    "NEFT & RTGS Transfers",
    "Account Closure Fee (within 14 days)",
    "Account Closure Fee (15 days to 12 months)",
],
    },
}
