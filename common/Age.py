# Age.py
"""CHAT ages to months, and months back to y;mm.
Age in months = years * 12 + months + days / 30.4375 (the average month length, 365.25 / 12).
Ages are shown as y;mm in whole months, rounded down.
"""
from __future__ import annotations
import re


class Age:
    """CHAT ages ('y;mm.dd') to months, and months back to 'y;mm'.

    Accepted: the WHOLE field must be an age, e.g. 2;06.15, 2;06.,
    2;6, 2;06 or 2; with months 0-11 and days 0-31.
    Any other field (e.g. '2;13' or '2;06.15x') gives None.
    """

    DAYS_PER_MONTH = 365.25 / 12                # 30.4375
    # A regex pattern to match a child's age in years, with optional months and optional days.
    PATTERN = re.compile(r"(\d+);(\d{1,2})?(?:\.(\d{1,2})?)?")
    MAX_MONTH = 11
    MAX_DAY = 31

    @staticmethod
    def months(age: str | None) -> float | None:
        """
        CHAT age 'y;mm.dd' -> age in months. None if the field is empty or is not a valid age.
        Args:
            age: CHAT age string in 'y;mm.dd' format, or None.
        Returns:
            Age in months as a float, or None if the age is empty or invalid.
        """
        m = Age.PATTERN.fullmatch((age or "").strip())
        if not m:
            return None
        years, months, days = int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0)
        if months > Age.MAX_MONTH or days > Age.MAX_DAY:
            return None
        return years * 12 + months + days / Age.DAYS_PER_MONTH

    @staticmethod
    def is_bad(age: str | None) -> bool:
        """
        True if the field has something in it, but it is not a valid CHAT age (e.g. '2;13' or '2;06x').
        Args:
            age: CHAT age string in 'y;mm.dd' format, or None.
        Returns:
            True if the field is filled in but is not a valid age; False if it is empty or a valid age.
        """
        return bool((age or "").strip()) and Age.months(age) is None

    @staticmethod
    def fmt(x: float) -> str:
        """
        Age in months -> 'y;mm', whole months rounded down (1;11.29 stays 1;11).
        Args:
            x: Age in months.
        Returns:
            Age as a string in 'y;mm' format.
        """
        whole = int(x)
        return f"{whole // 12};{whole % 12:02d}"
