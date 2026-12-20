from sars.env import SearchEnv, load_questions, parse_action
from sars.textnorm import exact_match, f1_score
from tests.tiny import tiny_data


def test_reward_is_normalized_exact_match():
    assert exact_match("The Seine.", "seine") == 1.0
    assert exact_match("Seine river", "Seine") == 0.0
    assert abs(f1_score("Seine river", "Seine") - 2 / 3) < 1e-9


def test_parse_action():
    assert parse_action("<search>capital of France</search>") == ("search", "capital of France")
    assert parse_action("x <answer> Paris </answer>") == ("answer", "Paris")
    assert parse_action("no tags")[0] == "invalid"
    assert parse_action("<search></search>")[0] == "invalid"


def test_search_is_deterministic_and_relevant(tmp_path):
    tiny_data(tmp_path)
    env = SearchEnv(tmp_path / "corpus.jsonl", top_k=2)
    a = env.search(["capital of France"])
    b = env.search(["capital of France"])
    assert a == b
    assert a[0][1][0] == "Paris"
    assert env.search(["   "])[0][0] == "No results."
    q = load_questions(tmp_path / "test.jsonl")[0]
    assert env.reward("the seine", q) == 1.0
