from pathlib import Path

root = Path("solar-flare-aditya")
dirs = [
    "data/raw/solexs/2026-05", "data/raw/solexs/2026-06",
    "data/raw/hel1os/2026-05", "data/raw/hel1os/2026-06",
    "data/raw/goes", "data/interim", "data/catalogues",
    "notebooks", "src", "app", "models", "reports", "docs",
]
for d in dirs:
    (root / d).mkdir(parents=True, exist_ok=True)

for f in ["README.md", "requirements.txt", "config.yaml",
          "docs/design_choices.md"]:
    (root / f).touch()

for m in ["io", "align", "background", "detect",
          "catalogue", "features", "models", "metrics"]:
    (root / "src" / f"{m}.py").touch()

(root / "src" / "__init__.py").touch()

(root / ".gitignore").write_text(
    "data/raw/\ndata/interim/\n__pycache__/\n.ipynb_checkpoints/\n*.zip\n"
)

(root / "config.yaml").write_text(
    "study_period:\n  start: 2026-05-01\n  end: 2026-06-30\n"
    "split:\n  train_end: 2026-06-15\n  val_end: 2026-06-23\n"
    "random_seed: 42\n"
)
print("Created", root.resolve())