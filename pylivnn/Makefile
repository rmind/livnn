PROJ=	livnn

all:
	uv build

lint:
	uv run ruff check --select I --fix .
	uv run ruff format .
	uv run cython-lint .

tests:
	uv sync
	uv pip install -e .
	uv run pytest tests

clean:
	rm -rf ./dist ./build $(PROJ).egg-info $(PROJ)/*.c $(PROJ)/*.so

.PHONY: all lint tests clean
