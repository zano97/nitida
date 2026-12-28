.PHONY: dev test clean backend-only frontend-only build install

dev:
	./run.sh

backend-only:
	./run.sh --backend-only

frontend-only:
	./run.sh --frontend-only

install:
	@test -d .venv || python3 -m venv .venv
	. .venv/bin/activate && pip install -q -r backend/requirements.txt
	cd frontend && npm install

build:
	cd frontend && npm run build

test:
	. .venv/bin/activate && cd backend && python -m pytest tests -q
	cd frontend && npx vitest run && npm run lint

clean:
	rm -rf .venv frontend/node_modules frontend/dist
	find . -type d -name __pycache__ -exec rm -rf {} +
