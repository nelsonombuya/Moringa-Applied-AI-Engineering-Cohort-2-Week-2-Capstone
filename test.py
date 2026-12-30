"""
Tests for the AfyaPlus capstone.

    pytest test.py          offline checks: masking, math tools, emergency route (no API calls)
    python test.py          live multi-turn demo through the real agent (needs OPENROUTER_API_KEY)
"""

import pytest

from app import (
    EMERGENCY_PATTERN,
    AfyaPlusAgent,
    PrivacyVault,
    calculate_bmi,
    calculate_copay,
    calculate_dose_volume,
)


@pytest.mark.parametrize(
    "phone",
    [
        "0712345678",
        "0712 345 678",
        "0712-345-678",
        "0110 123456",
        "+254712345678",
        "+254 712 345 678",
        "+254-712-345-678",
        "254712345678",
        "00254 712 345678",
        "+254 (0) 712 345 678",
        "(0712) 345678",
        "020 2345678",
        "0712.345.678",
        "0712/345/678",
        "0712_345_678",
        "712345678",
        "712 345 678",
        "041 2345678",
        "(041) 2345678",
        "+254 41 2345678",
        "051 234567",
        "0800 723 456",
        "0712\u2013345\u2013678",
    ],
)
def test_phone_formats_are_masked(phone):
    vault = PrivacyVault()
    masked = vault.mask(f"Call {phone} today")
    assert "[PHONE_1]" in masked and not any(
        c.isdigit() for c in masked.replace("[PHONE_1]", "")
    )
    assert vault.unmask(masked) == f"Call {phone} today"


def test_email_masking_and_stable_tokens():
    vault = PrivacyVault()
    masked = vault.mask("Jane.Doe+claims@mail.co.ke, 0712345678, +254 712 345 678")
    assert masked == "[EMAIL_1], [PHONE_1], [PHONE_1]"


@pytest.mark.parametrize(
    "text",
    [
        "Bill is KES 120000",
        "Weight 18.5 kg, height 1.10 m",
        "Claim 2026-12-28",
        "Visit on 07/12/2026 10:30",
        "Seen 04-12-2026 1030 hrs",
        "Limit is KES 712,345,678",
        "Ratio 0.4512345678",
        "Member 88123456",
    ],
)
def test_ordinary_numbers_are_left_alone(text):
    assert PrivacyVault().mask(text) == text


def test_dose_volume():
    values = {
        "weight_kg": 20,
        "dose_mg_per_kg": 15,
        "concentration_mg_per_ml": 24,
        "max_dose_mg": 1000,
    }
    assert "12.50 ml" in calculate_dose_volume.invoke(values)
    assert "capped" in calculate_dose_volume.invoke(values | {"weight_kg": 90})


def test_tools_reject_bad_input():
    assert calculate_bmi.invoke({"weight_kg": 70, "height_m": 170}).startswith("ERROR")
    assert calculate_copay.invoke(
        {"bill_kes": -1, "copay_percent": 20, "limit_remaining_kes": 0}
    ).startswith("ERROR")


def test_copay_respects_remaining_limit():
    result = calculate_copay.invoke(
        {"bill_kes": 10000, "copay_percent": 20, "limit_remaining_kes": 5000}
    )
    assert (
        "Insurer pays KES 5,000.00" in result and "member pays KES 5,000.00" in result
    )


@pytest.mark.parametrize(
    "text", ["He has chest pain", "Mtoto anapumua kwa shida", "she had a seizure"]
)
def test_emergency_phrases(text):
    assert EMERGENCY_PATTERN.search(text)


def demo() -> None:
    agent = AfyaPlusAgent()
    for message in [
        "I'm on the Silver plan. My number is 0712 345 678 and my email is wanjiku@example.co.ke. What is my outpatient co-pay?",
        "So how much do I pay on a KES 8,000 visit if I have used none of my limit?",
        "Please confirm the phone number and email you have for me.",
        "Paracetamol suspension volume for a child weighing 18 kg?",
        "Does the Gold plan cover dental implants?",
        "My father has chest pain right now.",
    ]:
        answer = agent.ask(message)
        print(f"\nUser:           {message}")
        print(f"Model received: {agent.last_masked_input}")
        print(f"Tools used:     {', '.join(agent.last_tools) or 'none'}")
        print(f"AfyaPlus:       {answer}")


if __name__ == "__main__":
    demo()
