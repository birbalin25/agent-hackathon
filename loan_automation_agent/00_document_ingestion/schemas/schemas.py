loan_limit_item = {
    "type": "object",
    "properties": {
        "year": {"type": "integer"},
        "agency": {"type": "string"},
        "number_units": {"type": "integer"},
        "region": {"type": "string"},
        "loan_category": {"type": "string"},
        "max_loan_amount": {"type": "number"},
        "floor_loan_amount": {"type": "number"}
    },
    "required": ["year", "agency", "number_units", "region", "loan_category", "max_loan_amount", "floor_loan_amount"],
    "additionalProperties": False,
}

loan_limits = {
    "type": "json_schema",
    "json_schema": {
        "name": "loan_limit_extraction",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "loan_limits": {
                    "type": "array",
                    "items": loan_limit_item
                }
            },
            "required": ["loan_limits"],
            "additionalProperties": False,
        },
    },
}