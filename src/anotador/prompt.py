"""Prompt del etiquetado original (notebook 06 de polarizacion-congreso), literal.

Se mantiene sin cambios para que la única diferencia con Mistral Large sea el modelo.
"""

PROMPT_TEMPLATE = """Dime si en la siguiente frase hay una acusación. Responde con 1 si la hay. Responde con 0 si no la hay.

Ejemplos:
Input: Ustedes son unos ladrones.
Output: 1
Input: Venimos a proponer la siguiente enmienda a la ley numero 3.01.
Output: 0

Input: {text}
Output:"""


def build_prompt(text: str) -> str:
    return PROMPT_TEMPLATE.format(text=text)
