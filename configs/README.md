# Environment files

`learnact-4b.env` and `learnact-8b.env` hold the settings used for the two runs.
Load one before running a script: `set -a; source configs/learnact-4b.env; set +a`.

The model is served locally by Ollama through its OpenAI-compatible endpoint
(`OPENAI_BASE_URL=http://localhost:11434/v1`). Settings that the run scripts check: `MODEL` (`qwen3-vl:4b-instruct-q8_0` or
`qwen3-vl:8b-instruct-q8_0`), `LEARNACT_COORD_MODE=norm1000`, and optionally `WORKERS`
(parallel requests; 3 for 4B, 2 for 8B) and `TAG`.
