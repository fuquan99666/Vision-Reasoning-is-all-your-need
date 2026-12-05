
from vreason.plugins.visualswap.scoring import (
    gold_rhs_number,
    is_var_equation,
    score_expr,
    score_sample,
)


def _mcq_sample():
    return {
        "id": "s1",
        "kind": "mcq",
        "gold_o": "B",
        "gold_o_letter": "B",
        "gold_m": "C",
        "gold_m_letter": "C",
        "choices": ["1", "2", "3", "4"],
        "choices_m": ["5", "6", "7", "8"],
    }


def test_score_sample_exp1_vs_exp2_use_different_gold():
    s = _mcq_sample()
    assert score_sample(s, "Answer: B", "exp1")[0] == 1.0
    assert score_sample(s, "Answer: B", "exp3")[0] == 1.0
    assert score_sample(s, "Answer: B", "exp2")[0] == 0.0
    assert score_sample(s, "Answer: C", "exp2")[0] == 1.0


def test_score_sample_none_output():
    assert score_sample(_mcq_sample(), None, "exp1") == (0.0, None)


def test_score_sample_open_numeric_and_equation():
    s = {"id": "s2", "kind": "open", "gold_o": "42", "gold_m": "43",
         "answer_type": "integer", "precision": None}
    assert score_sample(s, "The answer is 42", "exp1")[0] == 1.0
    assert score_sample(s, "The answer is 42", "exp2")[0] == 0.0

    eq = {"id": "s3", "kind": "open", "gold_o": "x = 5", "gold_m": "x = 6"}
    assert score_sample(eq, "so x=5", "exp1")[0] == 1.0
    assert score_sample(eq, "so x=5", "exp2")[0] == 0.0


def test_gold_helpers():
    assert is_var_equation("x = 4")
    assert is_var_equation("f(x) = 2x")
    assert is_var_equation("y = 4")
    assert not is_var_equation("2 + 2 = 4")
    assert gold_rhs_number("2 + 2 = 4") == 4.0
    assert gold_rhs_number("x = 4") is None
    assert score_expr(r"$x=5$", "x = 5") == 1.0
