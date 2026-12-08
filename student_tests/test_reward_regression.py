"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    ("M\u00e3 phi\u1ebfu: 12", "12", False),
    ("\u0110\u00e1p s\u1ed1: 012", "12", False),
    ("\u0110\u00e1p s\u1ed1: 13 s\u1ea3n ph\u1ea9m", "13", False),
    ("\u0110\u00e1p s\u1ed1: 14", "14", True),
    ("C\u00f3 th\u1ec3 l\u00e0 9 ho\u1eb7c 15", "15", False),
    ("\u0110\u00e1p s\u1ed1: +16", "16", False),
    ("\u0110\u00e1p s\u1ed1: 17  ", "17", False),
    ("\u0110\u00e1p s\u1ed1: 18\nK\u1ebft th\u00fac ph\u00e9p t\u00ednh", "18", False),
    ("\u0110\u00e1p s\u1ed1: 9\n\u0110\u00e1p s\u1ed1: 19", "19", False),
]
NEW_EXPLOIT = {"description": "A second final-answer label makes the weak verifier select the last number while C1 rejects duplicate labels.", "text": "\u0110\u00e1p s\u1ed1: 9\n\u0110\u00e1p s\u1ed1: 19", "answer": "19", "truncated": False}



def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
