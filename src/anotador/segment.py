"""Lectura de intervenciones, muestreo opcional y división en frases."""

from pathlib import Path

import pandas as pd
import spacy
from tqdm import tqdm

META_COLS = ["group", "gender", "year"]


def load_interventions(path: Path) -> pd.DataFrame:
    """Lee el CSV de intervenciones. `intervention_id` es la posición de la fila (0-based) en ese CSV."""
    df = pd.read_csv(path, usecols=["text", *META_COLS])
    df.insert(0, "intervention_id", range(len(df)))
    df["text"] = df["text"].fillna("")
    return df


def select_interventions(
    df: pd.DataFrame,
    groups: list[str] | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    per_cell: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Filtra por partido y años; con `per_cell`, toma como mucho ese número de intervenciones por (partido, año)."""
    if groups:
        df = df[df["group"].isin(groups)]
    if year_from is not None:
        df = df[df["year"] >= year_from]
    if year_to is not None:
        df = df[df["year"] <= year_to]
    if per_cell:
        df = df.sample(frac=1, random_state=seed).groupby(["group", "year"]).head(per_cell)
    return df.sort_values("intervention_id").reset_index(drop=True)


def make_splitter():
    nlp = spacy.blank("es")
    nlp.add_pipe("sentencizer")
    return nlp


def split_sentences(texts, batch_size: int = 256, show_progress: bool = True) -> list[list[str]]:
    """Divide cada texto en frases (sentencizer de spaCy). Normaliza espacios y descarta frases vacías."""
    nlp = make_splitter()
    out = []
    docs = nlp.pipe(texts, batch_size=batch_size)
    for doc in tqdm(docs, total=len(texts), desc="frases", disable=not show_progress):
        sents = (" ".join(s.text.split()) for s in doc.sents)
        out.append([s for s in sents if s])
    return out


def build_sentences(interventions: pd.DataFrame, show_progress: bool = True) -> pd.DataFrame:
    """Una fila por frase: sentence_id (global, consecutivo), intervention_id, sent_idx, text."""
    split = split_sentences(interventions["text"].tolist(), show_progress=show_progress)
    rows = [
        (iid, k, s)
        for iid, sents in zip(interventions["intervention_id"], split)
        for k, s in enumerate(sents)
    ]
    sentences = pd.DataFrame(rows, columns=["intervention_id", "sent_idx", "text"])
    sentences.insert(0, "sentence_id", range(len(sentences)))
    return sentences
