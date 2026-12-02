"""Turns a spoken deadline ("by Friday", "tomorrow afternoon") into a calendar date, relative to the
meeting date. Returns None when the phrase cannot be resolved; the app then leaves the date empty
instead of guessing."""
import calendar
import re
from datetime import date, timedelta

WEEKDAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
          "september": 9, "october": 10, "november": 11, "december": 12,
          "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
          "oct": 10, "nov": 11, "dec": 12}
PART_OF_DAY = {"morning": "09:00", "noon": "12:00", "afternoon": "15:00", "evening": "18:00"}
_WD = "|".join(WEEKDAYS)
_MO = "|".join(sorted(MONTHS, key=len, reverse=True))


def _next_weekday(ref, idx):
    """Next occurrence strictly after `ref` (the same weekday means next week)."""
    return ref + timedelta(days=(idx - ref.weekday() - 1) % 7 + 1)


def resolve_deadline(text, ref):
    """-> {"date": date, "time": "HH:MM" or None} or None."""
    if not text or not str(text).strip():
        return None
    t = str(text).lower()
    when = None

    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", t)
    if m:
        h = int(m.group(1)) % 12 + (12 if m.group(3) == "pm" else 0)
        when = f"{h:02d}:{int(m.group(2) or 0):02d}"
    else:
        for word, hhmm in PART_OF_DAY.items():
            if re.search(rf"\b{word}\b", t):
                when = hhmm
                break

    d = None
    if re.search(r"\b(today|tonight)\b", t):
        d = ref
    elif re.search(r"\btomorrow\b", t):
        d = ref + timedelta(days=1)
    elif (m := re.search(r"\bin\s+(\d+)\s*(day|week|minute|min|hour|hr)s?\b", t)):
        n, unit = int(m.group(1)), m.group(2)
        d = ref + timedelta(days=n if unit == "day" else 7 * n if unit == "week" else 0)
    elif re.search(r"\bend of (the )?month\b|\beom\b", t):
        d = ref.replace(day=calendar.monthrange(ref.year, ref.month)[1])
    elif re.search(r"\bend of (the )?week\b|\bthis week\b|\beow\b", t):
        d = ref if ref.weekday() >= 4 else ref + timedelta(days=4 - ref.weekday())
    elif re.search(r"\bend of (the )?day\b|\beod\b", t):
        d = ref
        when = when or "17:00"
    elif (m := re.search(rf"\bnext\s+({_WD})\b", t)):
        d = ref + timedelta(days=7 - ref.weekday()) + timedelta(days=WEEKDAYS[m.group(1)])
    elif re.search(r"\bnext week\b", t):
        d = ref + timedelta(days=7)
    elif (m := re.search(rf"\b({_WD})\b", t)):
        d = _next_weekday(ref, WEEKDAYS[m.group(1)])
    else:
        m = (re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MO})\b", t)
             or re.search(rf"\b({_MO})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", t))
        if m:
            a, b = m.groups()
            day, month = (int(a), MONTHS[b]) if a.isdigit() else (int(b), MONTHS[a])
            try:
                d = date(ref.year, month, day)
                if d < ref:
                    d = date(ref.year + 1, month, day)
            except ValueError:
                d = None
        elif (m := re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\b", t)):
            day = int(m.group(1))
            y, mo = ref.year, ref.month
            for _ in range(2):
                if day <= calendar.monthrange(y, mo)[1] and date(y, mo, day) >= ref:
                    d = date(y, mo, day)
                    break
                y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)

    if d is None and when is not None:
        d = ref                                   # "by 5pm": the meeting day itself
    if d is None:
        return None
    return {"date": d, "time": when}
