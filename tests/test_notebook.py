import ast
import json
from pathlib import Path

from IPython.core.inputtransformer2 import TransformerManager

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_syntax():
    for path in ROOT.glob("*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                compile(TransformerManager().transform_cell(source), f"{path.name}:{i}", "exec")


def load_definitions(filename, names, namespace):
    notebook = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse(TransformerManager().transform_cell("".join(cell["source"])))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), namespace)
    return namespace

def test_linear_models_learn_separable_examples():
    import numpy as np
    ns = load_definitions("spotify_churn_analysis.ipynb", {"Perceptron", "Adaline"}, {"np": np})
    x = np.array([[-2.], [-1.], [1.], [2.]])
    y = np.array([-1, -1, 1, 1])
    for name in ("Perceptron", "Adaline"):
        model = ns[name](learning_rate=0.1, epochs=100).fit(x, y)
        np.testing.assert_array_equal(model.predict(x), y)
    assert model.losses[-1] < model.losses[0]
