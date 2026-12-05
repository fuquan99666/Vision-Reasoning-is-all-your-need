from vreason.plugins.visualswap.parsers import (
    extract_final_letter,
    extract_final_number,
    extract_number,
    extract_option,
    mean_relative_accuracy,
    norm_text,
    parse_pred,
    to_numbers,
)


def test_norm_text_strips_boxed_and_punctuation():
    assert norm_text(r"The answer is \boxed{42}.") == "the answer is 42"


def test_to_numbers_handles_commas_and_latex():
    assert to_numbers(r"$1,234.5$ and \text{7}") == [1234.5, 7.0]


def test_extract_final_letter_prefers_answer_line():
    assert extract_final_letter("Reasoning...\nAnswer: (C)") == "C"
    assert extract_final_letter("So the final answer is B") == "B"


def test_extract_final_letter_ignores_letters_inside_words():
    assert extract_final_letter("A cat sat on the mat. Answer: D") == "D"


def test_extract_final_number_prefers_last_number_on_answer_line():
    text = "We compute 3 + 4 = 7 first.\nFinal answer: 7"
    assert extract_final_number(text) == 7.0
    assert extract_number(text) == "7"


def test_parse_pred_mcq_maps_choice_text():
    assert parse_pred("The correct option is (B).", "mcq") == "B"
    assert parse_pred("blue", "mcq", ["red", "blue"]) == "B"
    assert parse_pred("nothing relevant", "mcq", ["red", "blue"]) is None


def test_parse_pred_open_returns_number():
    assert parse_pred("Therefore the answer is 12.5", "open") == 12.5


def test_extract_option_spatial_format():
    assert extract_option("Reasoning here.\nAnswer: C") == "C"
    assert extract_option("I pick (A)") == "A"
    assert extract_option("no option") is None


def test_mean_relative_accuracy_bounds():
    assert mean_relative_accuracy(10.0, 10.0) == 1.0
    assert mean_relative_accuracy(0.0, 10.0) == 0.0
    assert mean_relative_accuracy(None, 10.0) == 0.0
    assert 0.0 < mean_relative_accuracy(9.0, 10.0) < 1.0
