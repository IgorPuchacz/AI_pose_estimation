# Colab Team Workflow Template

Szablon projektu ML/DL do pracy zespołowej i pracy z agentem AI:
- **`notebooks/01_orchestrator.ipynb`** — cienki orkiestrator uruchamiany na Google Colab (GPU) lub lokalnie.
- **`src/ml_project/`** — właściwa logika podzielona na małe, testowalne moduły `.py`.
- **`tests/`** — testy jednostkowe do szybkiej weryfikacji lokalnej przed wrzuceniem zmian na GPU.
- **`AGENTS.md`** — zasady dla agentów AI pracujących nad repozytorium.

## Struktura projektu

```text
colab-team-workflow/
├── AGENTS.md
├── pyproject.toml
├── README.md
├── notebooks/
│   └── 01_orchestrator.ipynb   # Cienki orkiestrator
├── src/
│   └── ml_project/
│       ├── __init__.py
│       ├── cache.py            # Cache kroków (.cache/ + opcjonalny GitHub Releases)
│       ├── config.py           # Konfiguracja eksperymentu
│       ├── data.py             # Dane i DataLoadery
│       ├── model.py            # Architektura modelu
│       ├── train.py            # Pętla treningowa i ewaluacja
│       └── utils.py            # Wykrywanie GPU/Colab, seed, ścieżki
└── tests/
    └── test_workflow.py        # Lokalne testy jednostkowe
```

## Szybki start lokalnie

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Uruchom testy lokalnie
pytest

# (Zalecane w zespole) Automatyczne czyszczenie outputów .ipynb przed commitem
nbstripout --install
```

## Praca w zespole (GitHub + AI Agent + Colab)

1. Każda osoba pracuje lokalnie na swoim branchu (`feature/nowy-model`, `fix/dataloader`) z agentem AI, modyfikując pliki w `src/ml_project/`.
2. Notebook `notebooks/01_orchestrator.ipynb` zmienia się rzadko (minimalizuje konflikty merge w JSON-ie notebooka).
3. Na Google Colab otwierasz notebook z GitHuba (`colab.research.google.com`), podajesz branch w pierwszej komórce, a Colab pobiera najnowszy kod z `src/` i uruchamia go na GPU.
4. Droższe kroki (`prepare_datasets`, `train_model`) automatycznie zapisują wyniki w lokalnym `.cache/` po hashu konfiguracji i kodu (opcjonalnie można włączyć współdzielenie przez GitHub Releases bez Google Drive).
5. Aby oddać/udostępnić raport z wynikami, po uruchomieniu notebooka w Colabie pobierz gotowy plik przez **File → Download → Download .ipynb** (lub PDF) — GitHub nadal trzyma czystą wersję bez outputów.
