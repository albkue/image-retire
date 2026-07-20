"""Text-based query extraction rules.

Business data and pure functions for deriving structured query parameters
(part category, part number) from OCR text. Kept free of transport and ML
dependencies so the rules are trivially unit-testable.
"""
import re
from typing import Optional


# Text-based part category keywords for OCR fallback
# When YOLO doesn't detect a part, scan OCR text for these keywords
TEXT_PART_KEYWORDS = {
    'engine_oil': ['engine oil', 'motor oil', '10w', '5w', '0w', 'synthetic oil', 'castrol', 'mobil 1', 'shell helix'],
    'air_filter': ['air filter', 'air cleaner', 'intake filter'],
    'cabin_filter': ['cabin filter', 'pollen filter', 'ac filter'],
    'fuel_filter': ['fuel filter', 'gasoline filter'],
    'brake_fluid': ['brake fluid', 'dot 3', 'dot 4', 'dot 5', 'brake oil'],
    'coolant': ['coolant', 'antifreeze', 'radiator fluid'],
    'transmission_fluid': ['transmission fluid', 'atf', 'gear oil', 'cvt fluid'],
    'power_steering_fluid': ['power steering fluid', 'steering oil'],
    'wiper_blade': ['wiper blade', 'windshield wiper', 'wiper rubber'],
    'battery': ['battery', 'accumulator', '12v battery'],
    'spark_plug': ['spark plug', 'ignition plug'],
    'brake_pad': ['brake pad', 'disc pad'],
    'oil_filter': ['oil filter'],
    'tire': ['tire', 'tyre', 'pneumatic'],
    'serpentine_belt': ['serpentine belt', 'drive belt', 'fan belt'],
    'timing_belt': ['timing belt', 'cam belt'],
    'shock_absorber': ['shock absorber', 'shock', 'strut', 'damper'],
    'headlight': ['headlight', 'headlamp', 'head light'],
    'taillight': ['taillight', 'tail lamp', 'rear light'],
    'muffler': ['muffler', 'silencer', 'exhaust'],
    'radiator': ['radiator'],
    'alternator': ['alternator', 'generator'],
    'starter': ['starter', 'starter motor'],
}


# Part numbers are typically alphanumeric codes like:
# - BP1234, BP-1234
# - W712/80, W712-80
# - 12345ABC
PART_NUMBER_PATTERNS = [
    r'\b[A-Z]{2,4}\d{2,5}[A-Z]?\b',
    r'\b[A-Z]{1,4}\d{2,4}[/-]\d{1,4}\b',
    r'\b\d{4,6}[A-Z]{1,4}\b',
]


def extract_part_type_from_text(text: str) -> Optional[str]:
    """Extract part category from OCR text using keyword matching.

    Args:
        text: OCR extracted text

    Returns:
        Part category string if matched, None otherwise
    """
    if not text:
        return None
    text_lower = text.lower()
    for category, keywords in TEXT_PART_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return category
    return None


def extract_part_number(text: str) -> Optional[str]:
    """Extract part number from OCR text.

    Args:
        text: OCR extracted text

    Returns:
        Part number string if found, None otherwise
    """
    if not text:
        return None

    for pattern in PART_NUMBER_PATTERNS:
        matches = re.findall(pattern, text.upper())
        if matches:
            return max(matches, key=len)

    return None
