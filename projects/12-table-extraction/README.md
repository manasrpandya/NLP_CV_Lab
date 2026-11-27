# table detection & extraction

find tables on a document image, recover their rows and columns, and read each cell. the two detection
methods are OpenCV ruled lines and the pretrained Table Transformer. they use the same structure model
and Tesseract OCR.

[try the demo](https://nlp-cv-lab.vercel.app/p/table-extraction) · [report](report/report.pdf) ·
[detection ONNX](https://huggingface.co/Xenova/table-transformer-detection) ·
[structure ONNX](https://huggingface.co/Xenova/table-transformer-structure-recognition)

## results

<!-- results:start -->

| method | AP@0.50 | AP@0.75 |
|---|---:|---:|
| ruled lines | 0.058 | 0.041 |
| Table Transformer INT8 | 0.990 | 0.990 |

| crops | structure-only TEDS with spans | exact cell text |
|---|---:|---:|
| all (32) | 0.994 | 53.2% |
| merged (16) | 0.989 | 41.4% |
| unmerged (16) | 1.000 | 65.9% |

<!-- results:end -->

detection uses the first 100 JPEGs in the official PubTables-1M detection test archive and their
matching XML labels. structure and OCR use the first 32 PubTables-1M OTSL v1.1 test crops, with the
dataset crop supplied to the structure model. the cell score is exact text after Unicode and whitespace
normalization, at the right anchor with the right row and column spans. empty reference cells are excluded.
the [report](report/report.pdf) gives the merge ablation, dataset limitations and example failures.

## run it

install python 3.12 and Tesseract with english language data. run these commands from the project directory.

~~~sh
uv sync
uv run pytest -q

# optional if eng is already installed in the system tessdata directory
mkdir -p data/tessdata
curl -fL https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/87416418657359cb625c412a48b6e1d6d41c29bd/eng.traineddata \
  -o data/tessdata/eng.traineddata

uv run python -m tab.samples data/samples
uv run python -m tab.extract data/samples/stock.png data/stock.json
uv run python -m tab.extract data/samples/stock.png data/stock-lines.json --method lines
~~~

the first run downloads the published INT8 ONNX checkpoints. a table in the CLI output includes a page
box and a crop box. its cells are in upright crop coordinates. the browser export maps them back to the
page and keeps any changes made in the editor. CSV puts merged text in the first slot of each span.

~~~sh
uv run python -m tab.data
uv run python -m tab.evaluate detection
uv run python -m tab.evaluate structure
uv run python -m tab.figs
uv run python -m tab.tables --site ../../web/lib/table-extraction/bench.json
(cd report && tectonic report.tex)
~~~

the page test fetch streams only the beginning of the large image archive. the crop test uses the dataset
viewer and caches the selected images and HTML in data/. use the optional backend flag to compare a
PyTorch checkpoint. on the lab machine, run the CUDA comparison under the shared GPU lock:

~~~sh
flock /home/pandya/Downloads/nlp_cv_lab_orch/locks/gpu.lock uv run python -m tab.evaluate detection --backend cuda
flock /home/pandya/Downloads/nlp_cv_lab_orch/locks/gpu.lock uv run python -m tab.evaluate parity --backend cuda
~~~

## browser

the table boxes and grid come from a background worker. Tesseract.js runs cell OCR in a separate worker.
first use needs network access for the two models and the english text reader. append ?ep=wasm to force
the CPU path. ruled lines works on grids with connected borders. clean, non-ruled tables generally work
better with the transformer. the editable table is useful for fixing OCR errors before export.
