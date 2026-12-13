# anotador-acusaciones

Clasifica frases de intervenciones del Congreso como acusación (1) o no (0) con un LLM de pesos abiertos, ejecutado en local con [vLLM](https://github.com/vllm-project/vllm).

Usa **el mismo prompt** con el que se etiquetó el corpus de [polarizacion-congreso](../polarizacion-congreso) con Mistral Large (notebook 06), sin cambios: la única diferencia es el modelo. Por defecto, `Qwen/Qwen3-8B-AWQ` (Apache 2.0), con el modo de razonamiento desactivado.

## Instalación

```bash
uv sync                # segmentar y agregar (cualquier máquina)
uv sync --extra gpu    # además vLLM, para anotar (Linux + GPU NVIDIA)
```

## Uso

Cada ejecución vive en su propia carpeta (`runs/<nombre>/`, ignorada por git).

```bash
# 1. Seleccionar intervenciones y dividirlas en frases
uv run anotador segment \
    --input ../polarizacion-congreso/data/processed/interventions_filtered_tagged.csv \
    --run runs/mvp --groups PP PSOE --per-cell 20

# 2. Anotar (en la máquina con GPU). Se puede interrumpir y relanzar: continúa donde lo dejó
uv run anotador annotate --run runs/mvp

# 3. Umbral y recuento por intervención
uv run anotador aggregate --run runs/mvp --threshold 0.5
```

- `--per-cell N`: como mucho N intervenciones por (partido, año), escogidas al azar con `--seed`. Sin él, todas las que pasen los filtros (`--groups`, `--year-from`, `--year-to`).
- `annotate --model` admite cualquier modelo de Hugging Face que cargue vLLM y en cuyo tokenizador `0` y `1` sean un único token. Con poca memoria de vídeo, baja `--max-model-len` o `--gpu-memory-utilization`.

## Salidas (en `runs/<nombre>/`)

| Fichero | Contenido |
|---|---|
| `interventions.parquet` | intervenciones seleccionadas: `intervention_id, group, gender, year` |
| `sentences.parquet` | una fila por frase: `sentence_id, intervention_id, sent_idx, text` |
| `parts/part-XXXXX.parquet` | anotación por bloques: `sentence_id, p_accusation, valid_mass, truncated` |
| `sentences_tagged.parquet` | frases con su probabilidad y la etiqueta `accusation` según el umbral |
| `interventions_tagged.csv` | `intervention_id, group, gender, year, number_of_accusations, number_of_sentences` (mismas columnas que el CSV original, sin el texto) |
| `segment.json`, `annotation.json` | parámetros de la ejecución (modelo, prompt, tamaño de bloque, huella de las frases) |

`intervention_id` es el número de fila (desde 0) en el CSV de entrada.

## Detalles

- **Probabilidad, no solo etiqueta.** Se genera un único token restringido a `0`/`1` y se guarda `p_accusation = P(1) / (P(0) + P(1))`. El umbral se aplica en `aggregate`, así que se puede cambiar sin volver a anotar.
- **`valid_mass`** es `P(0) + P(1)` antes de restringir la salida: si es bajo, el modelo quería responder otra cosa y la etiqueta es poco fiable. `aggregate` informa del porcentaje de frases con masa < 0,5.
- **Frases.** Se dividen con el `sentencizer` de spaCy (determinista y sin modelo). La división del etiquetado original no se conserva; con este método coincide el número de frases en un 54 % de las intervenciones, así que la comparación con Mistral Large debe hacerse en agregado (partido × año), no frase a frase.
- **Frases muy largas** (errores de OCR o de puntuación) se recortan a `--max-chars` caracteres (4000 por defecto) y quedan marcadas en `truncated`.
- **Reanudar.** Si se relanza `annotate` con otro modelo, prompt o tamaño de bloque sobre una ejecución empezada, se detiene en vez de mezclar resultados.

## Tests

```bash
uv run pytest
```

Los tests usan un modelo simulado: no hace falta GPU.
