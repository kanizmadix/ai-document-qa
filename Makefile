.PHONY: install run dev test lint format docker compose-up compose-down clean

install:
	python -m pip install --upgrade pip
	pip install -r requirements.txt

run:
	uvicorn main:app --host 0.0.0.0 --port 8000

dev:
	uvicorn main:app --reload --host 0.0.0.0 --port 8000

test:
	pytest -q

lint:
	ruff check .

format:
	ruff format .

docker:
	docker build -t document-qa:latest .

compose-up:
	docker compose up -d --build

compose-down:
	docker compose down

clean:
	rm -rf indexes __pycache__ */__pycache__ .pytest_cache document_qa.db
