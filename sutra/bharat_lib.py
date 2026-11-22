"""India-First Standard Library ('bharat') for Sutra v8.0."""

import re
from typing import Dict


def rupaye(amount: float) -> str:
    """Format number in Indian Rupee Lakh/Crore style: 125000 -> ₹1,25,000.00"""
    val = float(amount)
    neg = val < 0
    val = abs(val)
    whole, dec = f"{val:.2f}".split(".")
    if len(whole) > 3:
        last3 = whole[-3:]
        rest = whole[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted = ",".join(reversed(groups)) + "," + last3
    else:
        formatted = whole
    return ("-₹" if neg else "₹") + formatted + "." + dec


def gst_jodo(amount: float, rate: float = 18.0) -> Dict[str, float]:
    amt = float(amount)
    r = float(rate)
    gst = round(amt * (r / 100.0), 2)
    return {"base": round(amt, 2), "gst": gst, "total": round(amt + gst, 2), "rate": r}


def gst_nikalo(total: float, rate: float = 18.0) -> Dict[str, float]:
    tot = float(total)
    r = float(rate)
    base = round(tot / (1.0 + r / 100.0), 2)
    gst = round(tot - base, 2)
    return {"base": base, "gst": gst, "total": round(tot, 2), "rate": r}


def emi_hisab(principal: float, annual_rate: float, months: int) -> Dict[str, float]:
    p = float(principal)
    r = float(annual_rate) / 12.0 / 100.0
    n = int(months)
    if p <= 0 or n <= 0 or float(annual_rate) < 0:
        raise ValueError("principal > 0, months > 0 aur annual_rate >= 0 hone chahiye.")
    if r == 0:
        emi = p / n
    else:
        emi = p * r * ((1 + r) ** n) / (((1 + r) ** n) - 1)
    total_pay = emi * n
    return {"monthly_emi": round(emi, 2), "total_interest": round(total_pay - p, 2), "total_payment": round(total_pay, 2)}


_WORDS_0_99 = [
    "Shunya", "Ek", "Do", "Teen", "Chaar", "Paanch", "Chhah", "Saat", "Aath", "Nau",
    "Das", "Gyarah", "Barah", "Terah", "Chaudah", "Pandrah", "Solah", "Satrah", "Atharah", "Unnees",
    "Bees", "Ikkees", "Baees", "Teyees", "Chaubees", "Pachees", "Chhabbees", "Sattaees", "Athaees", "Untees",
    "Tees", "Ikattees", "Battees", "Taintees", "Chautees", "Paintees", "Chhattees", "Saintees", "Adtees", "Untalis",
    "Chalis", "Iktalis", "Bayalis", "Taintalis", "Chauwalis", "Paintalis", "Chhiyalis", "Saintalis", "Adtalis", "Unchas",
    "Pachaas", "Ikyawan", "Bawan", "Tirpan", "Chauwan", "Pachpan", "Chhappan", "Sattawan", "Athawan", "Unsath",
    "Saath", "Iksath", "Basath", "Tirsath", "Chausath", "Painsath", "Chhiyasath", "Sadsath", "Adsath", "Unhattar",
    "Sattar", "Ikhattar", "Bahattar", "Tihattar", "Chauhattar", "Pachhattar", "Chihattar", "Sathattar", "Athhattar", "Uniyasi",
    "Assi", "Ikyasi", "Bayasi", "Tirasi", "Chaurasi", "Pachasi", "Chhiyasi", "Sattasi", "Athasi", "Nawasi",
    "Nabbe", "Ikyanabe", "Bayanabe", "Tiranabe", "Chauranabe", "Pachanabe", "Chhiyanabe", "Sattanabe", "Athanabe", "Ninyanabe",
]

def _two_digits(n: int) -> str:
    return _WORDS_0_99[n] if 0 <= n < 100 else str(n)


def shabdon_mein(num) -> str:
    """Convert number (int or float) into authentic Hinglish words (Hazaar, Lakh, Crore)."""
    if isinstance(num, float) and not num.is_integer():
        if num < 0:
            return "Minus " + shabdon_mein(-num)
        whole_str, dec_str = str(num).split(".", 1)
        dec_words = " ".join(_WORDS_0_99[int(d)] for d in dec_str if d.isdigit())
        return f"{shabdon_mein(int(whole_str))} Dashamlav {dec_words}".strip()
    n = int(num)
    if n < 0:
        return "Minus " + shabdon_mein(-n)
    if n == 0:
        return "Shunya"
    parts = []
    crore, n = divmod(n, 10000000)
    lakh, n = divmod(n, 100000)
    hazaar, n = divmod(n, 1000)
    sau, rem = divmod(n, 100)
    if crore:
        parts.append((_two_digits(crore) if crore < 100 else shabdon_mein(crore)) + " Crore")
    if lakh:
        parts.append(_two_digits(lakh) + " Lakh")
    if hazaar:
        parts.append(_two_digits(hazaar) + " Hazaar")
    if sau:
        parts.append(_WORDS_0_99[sau] + " Sau")
    if rem:
        parts.append(_two_digits(rem))
    return " ".join(parts)


def pin_check(pin: str) -> bool:
    return bool(re.match(r"^[1-9][0-9]{5}$", str(pin).strip()))


def phone_check(num: str) -> bool:
    s = re.sub(r"[\s\-]", "", str(num).strip())
    if s.startswith("+91"):
        s = s[3:]
    return bool(re.match(r"^[6-9][0-9]{9}$", s))
