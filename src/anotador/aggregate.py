"""Une los bloques anotados y agrega por intervención, con las columnas del CSV original."""

from pathlib import Path

import pandas as pd


def load_annotations(run_dir: Path) -> pd.DataFrame:
    files = sorted((run_dir / "parts").glob("part-*.parquet"))
    if not files:
        raise SystemExit(f"No hay bloques anotados en {run_dir / 'parts'}")
    return pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)


def aggregate(run_dir: Path, threshold: float = 0.5) -> pd.DataFrame:
    sentences = pd.read_parquet(run_dir / "sentences.parquet", columns=["sentence_id", "intervention_id", "sent_idx", "text"])
    annotations = load_annotations(run_dir)
    tagged = sentences.merge(annotations, on="sentence_id", how="left")

    missing = tagged["p_accusation"].isna().sum()
    if missing:
        print(f"Aviso: {missing} de {len(tagged)} frases sin anotar; se excluyen del recuento.")
        tagged = tagged.dropna(subset=["p_accusation"])

    tagged["accusation"] = (tagged["p_accusation"] >= threshold).astype(int)
    tagged.to_parquet(run_dir / "sentences_tagged.parquet", index=False)

    counts = tagged.groupby("intervention_id").agg(
        number_of_accusations=("accusation", "sum"),
        number_of_sentences=("accusation", "size"),
    )
    interventions = pd.read_parquet(run_dir / "interventions.parquet", columns=["intervention_id", "group", "gender", "year"])
    out = interventions.join(counts, on="intervention_id", how="inner")
    out.to_csv(run_dir / "interventions_tagged.csv", index=False)

    low_mass = (tagged["valid_mass"] < 0.5).mean()
    print(
        f"{len(tagged)} frases, {out['number_of_accusations'].sum()} acusaciones "
        f"({tagged['accusation'].mean():.1%}) con umbral {threshold}. "
        f"Frases con masa '0'+'1' < 0,5: {low_mass:.1%}"
    )
    return out
