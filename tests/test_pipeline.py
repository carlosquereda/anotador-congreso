import math

import pandas as pd
import pytest

from anotador.aggregate import aggregate
from anotador.annotate import annotate, p_from_logprobs
from anotador.prompt import build_prompt
from anotador.segment import build_sentences, select_interventions


def test_prompt_inserts_text_with_braces():
    p = build_prompt("Usted dijo {algo}.")
    assert p.endswith("Input: Usted dijo {algo}.\nOutput:")


def test_p_from_logprobs():
    p, mass = p_from_logprobs({0: math.log(0.2), 1: math.log(0.6)}, 0, 1, sampled=1)
    assert p == pytest.approx(0.75) and mass == pytest.approx(0.8)
    assert p_from_logprobs({1: math.log(0.9)}, 0, 1, sampled=1) == pytest.approx((1.0, 0.9))
    assert p_from_logprobs({7: -0.1}, 0, 1, sampled=0) == (0.0, 0.0)


def interventions():
    return pd.DataFrame(
        {
            "intervention_id": [0, 1, 2, 3],
            "text": ["Ustedes son unos ladrones. Gracias.", "Propongo una enmienda.", "", "Primero hablo yo. Luego usted. Al final votamos."],
            "group": ["PP", "PSOE", "PP", "PP"],
            "gender": ["Male", "Female", "Male", "Male"],
            "year": [1990, 1990, 1990, 1991],
        }
    )


def test_select_and_segment():
    df = select_interventions(interventions(), groups=["PP"], per_cell=1, seed=0)
    assert set(df["year"]) == {1990, 1991} and len(df) == 2
    s = build_sentences(interventions(), show_progress=False)
    assert s.groupby("intervention_id").size().to_dict() == {0: 2, 1: 1, 3: 3}
    assert list(s["sentence_id"]) == list(range(len(s)))


class FakeEngine:
    def __init__(self):
        self.calls = 0

    def score(self, prompts):
        self.calls += 1
        return [(0.9 if "ladrones" in p.split("Input: ")[-1] else 0.1, 1.0) for p in prompts]


def test_annotate_resume_and_aggregate(tmp_path):
    df = interventions()
    df.drop(columns="text").to_parquet(tmp_path / "interventions.parquet")
    build_sentences(df, show_progress=False).to_parquet(tmp_path / "sentences.parquet")

    engine = FakeEngine()
    annotate(tmp_path, lambda: engine, "fake", chunk_size=2)
    assert engine.calls == 3
    annotate(tmp_path, lambda: pytest.fail("no debería cargar el modelo"), "fake", chunk_size=2)
    with pytest.raises(SystemExit):
        annotate(tmp_path, lambda: engine, "otro-modelo", chunk_size=2)

    out = aggregate(tmp_path).set_index("intervention_id")
    assert out.loc[0, "number_of_accusations"] == 1 and out.loc[0, "number_of_sentences"] == 2
    assert out.loc[3, "number_of_accusations"] == 0 and out.loc[3, "number_of_sentences"] == 3
