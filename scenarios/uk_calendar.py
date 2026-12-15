"""Days on which a UK general practice is closed, for the scenario generators and the plausibility check."""

from __future__ import annotations

from datetime import date, timedelta

# GP core hours exclude Good Friday, Christmas Day and bank holidays (NHS (General Medical Services
# Contracts) Regulations 2015, regulation 3, https://www.legislation.gov.uk/uksi/2015/1862/regulation/3/made).
# The usual England and Wales rules match https://www.gov.uk/bank-holidays.json for 2021 to 2029 apart
# from these one-off changes.
EXTRA_BANK_HOLIDAYS = {date(2022, 6, 2), date(2022, 6, 3), date(2022, 9, 19), date(2023, 5, 8)}
MOVED_BANK_HOLIDAYS = {date(2022, 5, 30)}


def _easter(year: int) -> date:
    """Return Easter Sunday (anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e, f = b // 4, b % 4, (b + 8) // 25
    h = (19 * a + b - d - (b - f + 1) // 3 + 15) % 30
    i, k = c // 4, c % 4
    weekday = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * weekday) // 451
    month, day = divmod(h + weekday - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _monday(year: int, month: int, last: bool = False) -> date:
    """Return the first (or the last) Monday of the month."""
    if last:
        end = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
        return end - timedelta(days=end.weekday())
    start = date(year, month, 1)
    return start + timedelta(days=(7 - start.weekday()) % 7)


def gp_closed(day: date) -> bool:
    """Return True on a weekend, Good Friday, Christmas Day or an England bank holiday."""
    if day.weekday() >= 5 or day in EXTRA_BANK_HOLIDAYS:
        return True
    year, easter = day.year, _easter(day.year)
    new_year = date(year, 1, 1)
    christmas = date(year, 12, 25)
    substitutes = {5: {date(year, 12, 27), date(year, 12, 28)}, 6: {date(year, 12, 27)}, 4: {date(year, 12, 28)}}
    holidays = {
        new_year + timedelta(days={5: 2, 6: 1}.get(new_year.weekday(), 0)),
        easter - timedelta(days=2), easter + timedelta(days=1),
        _monday(year, 5), _monday(year, 5, last=True), _monday(year, 8, last=True),
        christmas, date(year, 12, 26), *substitutes.get(christmas.weekday(), set()),
    }
    return day in holidays - MOVED_BANK_HOLIDAYS


def open_day(day: date) -> date:
    """Return the day, or the next day after it when the practice is open."""
    while gp_closed(day):
        day += timedelta(days=1)
    return day
