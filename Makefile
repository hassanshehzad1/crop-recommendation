.PHONY: setup lint test app

setup:
	pip install -r requirements.txt
	pre-commit install

lint:
	ruff check .

test:
	pytest

app:
	streamlit run app/app.py
