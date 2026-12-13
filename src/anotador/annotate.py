"""Anotación por lotes con un LLM local. Se puede interrumpir y reanudar: cada bloque se guarda en su propio parquet."""

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Protocol

import pandas as pd
from tqdm import tqdm

from .prompt import PROMPT_TEMPLATE, build_prompt


class Engine(Protocol):
    def score(self, prompts: list[str]) -> list[tuple[float, float]]:
        """Para cada prompt devuelve (P(1) normalizada entre "0" y "1", masa de probabilidad en "0"+"1")."""
        ...


def p_from_logprobs(logprobs: dict[int, float], id0: int, id1: int, sampled: int) -> tuple[float, float]:
    """P(acusación) = P(1) / (P(0) + P(1)) a partir de los logprobs del primer token.

    Si ninguno de los dos tokens aparece entre los logprobs devueltos, se usa el token generado
    (que está restringido a "0"/"1") y la masa se marca como 0.
    """
    p0 = math.exp(logprobs[id0]) if id0 in logprobs else 0.0
    p1 = math.exp(logprobs[id1]) if id1 in logprobs else 0.0
    mass = p0 + p1
    if mass == 0.0:
        return (1.0 if sampled == id1 else 0.0), 0.0
    return p1 / mass, mass


class VLLMEngine:
    def __init__(
        self,
        model: str,
        max_model_len: int = 2048,
        gpu_memory_utilization: float = 0.90,
        enable_thinking: bool = False,
        top_logprobs: int = 20,
    ):
        from vllm import LLM, SamplingParams

        self.llm = LLM(
            model=model,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=True,
        )
        self.tok = self.llm.get_tokenizer()
        self.enable_thinking = enable_thinking
        self.id0 = self._single_token("0")
        self.id1 = self._single_token("1")
        self.params = SamplingParams(
            max_tokens=1,
            temperature=0.0,
            logprobs=top_logprobs,
            allowed_token_ids=[self.id0, self.id1],
        )

    def _single_token(self, s: str) -> int:
        ids = self.tok.encode(s, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{s!r} no es un único token en este tokenizador: {ids}")
        return ids[0]

    def _format(self, prompt: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,  # Qwen3; otras plantillas lo ignoran
        )

    def score(self, prompts: list[str]) -> list[tuple[float, float]]:
        outputs = self.llm.generate([self._format(p) for p in prompts], self.params, use_tqdm=False)
        result = []
        for out in outputs:
            comp = out.outputs[0]
            lps = {tid: lp.logprob for tid, lp in comp.logprobs[0].items()}
            result.append(p_from_logprobs(lps, self.id0, self.id1, comp.token_ids[0]))
        return result


def _fingerprint(sentences: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(sentences[["sentence_id", "text"]], index=False).values.tobytes())
    return h.hexdigest()[:16]


def annotate(run_dir: Path, engine_factory, model: str, chunk_size: int = 2000, max_chars: int = 4000) -> None:
    """Anota todas las frases de `run_dir/sentences.parquet` y escribe `run_dir/parts/part-XXXXX.parquet`.

    `engine_factory` solo se llama si queda algún bloque pendiente (cargar el modelo es lento).
    """
    sentences = pd.read_parquet(run_dir / "sentences.parquet", columns=["sentence_id", "text"])
    parts = run_dir / "parts"
    parts.mkdir(exist_ok=True)

    config = {
        "model": model,
        "prompt": PROMPT_TEMPLATE,
        "chunk_size": chunk_size,
        "max_chars": max_chars,
        "n_sentences": len(sentences),
        "sentences_fingerprint": _fingerprint(sentences),
    }
    config_path = run_dir / "annotation.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        diff = {k for k in config if previous.get(k) != config[k]}
        if diff:
            raise SystemExit(
                f"Esta ejecución ya se empezó con otra configuración ({', '.join(sorted(diff))}). "
                f"Usa otra carpeta o borra {parts} y {config_path}."
            )
    else:
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2))

    n_chunks = math.ceil(len(sentences) / chunk_size)
    pending = [i for i in range(n_chunks) if not (parts / f"part-{i:05d}.parquet").exists()]
    print(f"{len(sentences)} frases, {n_chunks} bloques, {len(pending)} pendientes")
    if not pending:
        return

    engine = engine_factory()
    for i in tqdm(pending, desc="bloques"):
        chunk = sentences.iloc[i * chunk_size : (i + 1) * chunk_size]
        texts = chunk["text"].str.slice(0, max_chars)
        scores = engine.score([build_prompt(t) for t in texts])
        df = pd.DataFrame(
            {
                "sentence_id": chunk["sentence_id"].to_numpy(),
                "p_accusation": [p for p, _ in scores],
                "valid_mass": [m for _, m in scores],
                "truncated": (chunk["text"].str.len() > max_chars).to_numpy(),
            }
        )
        tmp = parts / f".part-{i:05d}.parquet.tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, parts / f"part-{i:05d}.parquet")
