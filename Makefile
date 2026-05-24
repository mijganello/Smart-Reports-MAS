setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip -q
	.venv/bin/pip install -r requirements.txt
	@echo "✓ Окружение готово. Активируй: source .venv/bin/activate"

run:
	.venv/bin/streamlit run app.py

.PHONY: setup run
