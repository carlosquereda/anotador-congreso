"""anotador segment | annotate | aggregate. Cada ejecución vive en su carpeta (runs/<nombre>/)."""

import argparse
import json
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3-8B-AWQ"


def cmd_segment(args):
    from .segment import build_sentences, load_interventions, select_interventions

    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    df = load_interventions(Path(args.input))
    df = select_interventions(df, args.groups, args.year_from, args.year_to, args.per_cell, args.seed)
    sentences = build_sentences(df)
    df.drop(columns="text").to_parquet(run / "interventions.parquet", index=False)
    sentences.to_parquet(run / "sentences.parquet", index=False)
    (run / "segment.json").write_text(json.dumps({k: v for k, v in vars(args).items() if k != "func"}, indent=2))
    print(f"{len(df)} intervenciones, {len(sentences)} frases -> {run}")


def cmd_annotate(args):
    from .annotate import VLLMEngine, annotate

    def factory():
        return VLLMEngine(
            args.model,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_thinking=args.thinking,
        )

    annotate(Path(args.run), factory, args.model, chunk_size=args.chunk_size, max_chars=args.max_chars)


def cmd_aggregate(args):
    from .aggregate import aggregate

    aggregate(Path(args.run), threshold=args.threshold)


def main(argv=None):
    p = argparse.ArgumentParser(prog="anotador", description=__doc__)
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("segment", help="selecciona intervenciones y las divide en frases")
    s.add_argument("--input", required=True, help="CSV con columnas text, group, gender, year")
    s.add_argument("--run", required=True, help="carpeta de la ejecución")
    s.add_argument("--groups", nargs="+", help="p. ej. PP PSOE")
    s.add_argument("--year-from", type=int)
    s.add_argument("--year-to", type=int)
    s.add_argument("--per-cell", type=int, help="máximo de intervenciones por (partido, año)")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(func=cmd_segment)

    a = sub.add_parser("annotate", help="anota las frases con el LLM (reanudable)")
    a.add_argument("--run", required=True)
    a.add_argument("--model", default=DEFAULT_MODEL)
    a.add_argument("--chunk-size", type=int, default=2000)
    a.add_argument("--max-chars", type=int, default=4000, help="se recortan las frases más largas")
    a.add_argument("--max-model-len", type=int, default=2048)
    a.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    a.add_argument("--thinking", action="store_true", help="activa el modo de razonamiento (Qwen3); no recomendado")
    a.set_defaults(func=cmd_annotate)

    g = sub.add_parser("aggregate", help="umbral y recuento por intervención")
    g.add_argument("--run", required=True)
    g.add_argument("--threshold", type=float, default=0.5)
    g.set_defaults(func=cmd_aggregate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
