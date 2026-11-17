#!/bin/sh
# gpu queue: pretrained readers, teacher logits, student with and without distillation, then the student's own eval
set -e
uv run python -m qa.runs distilbert tinyroberta roberta-base deberta-base roberta-large
uv run python -m qa.train --only-teacher
uv run python -m qa.train --out student
uv run python -m qa.runs student
uv run python -m qa.train --out student-hard --hard --ep 2
uv run python -m qa.runs student-hard
