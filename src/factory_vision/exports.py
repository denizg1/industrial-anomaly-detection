"""Serialize experiment and station records for local use."""

import csv
from io import StringIO


def csv_text(fields, rows) -> str:
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()
