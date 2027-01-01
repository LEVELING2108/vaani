import bz2
from pathlib import Path

from eval.questions import LANGUAGES, load_facts
from ml.question_language.train import learn, pieces, tatoeba_questions, wrong_share


def test_weights_are_positive_for_marathi_and_rare_groups_are_left_out() -> None:
    weights = learn({"hi": ["है"] * 5 + ["कल"], "mr": ["आहे"] * 5})

    assert weights["^है$"] < 0 < weights["आहे"]
    assert not any("ल" in group for group in weights)


def test_a_question_is_in_one_half_only(tmp_path: Path) -> None:
    sentences = [f"प्रश्न {word}?" for word in ("एक", "दोन", "तीन", "चार", "पाच", "सहा")]
    others = ["हे वाक्य आहे.", "English?"]
    rows = [f"{number}\tmar\t{text}" for number, text in enumerate(sentences + others)]
    path = tmp_path / "mar.tsv.bz2"
    path.write_bytes(bz2.compress("\n".join(rows).encode()))

    first, second = tatoeba_questions(path, 0), tatoeba_questions(path, 1)

    assert sorted(first + second) == sorted(sentences)
    assert first == tatoeba_questions(path, 0)


def test_pieces_skip_numbers_and_english() -> None:
    assert pieces("एक दोन तीन 10 चार पाच Form सहा सात आठ नऊ दहा", 3) == ["एक दोन तीन", "आठ नऊ दहा"]


def test_no_evaluation_question_is_taken_for_another_language() -> None:
    for language in LANGUAGES:
        questions = [fact.wording(language).question for fact in load_facts()]
        assert wrong_share(questions, language) == 0
