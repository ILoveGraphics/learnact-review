# Changes to the official LearnAct offline code

Apply on top of <https://github.com/lgy0404/LearnAct> (commit `5ad6c32`):

```bash
git clone https://github.com/lgy0404/LearnAct && cd LearnAct && git checkout 5ad6c32
git apply /path/to/patches/learnact_offline_fixes.patch
cp -r /path/to/patches/new_files/* .
```

`learnact_offline_fixes.patch` modifies `gen_messages.py`, `offline_infer.py` and `utils/llm.py`;
`new_files/utils/coord_adapter.py` is new (rescaling between screen pixels and the 0–1000 grid).
Together they make the following changes (report Table 3):

| Released behavior | Our change |
|---|---|
| Requests always name `gpt-4o-mini`; `--model` is ignored | Use the given model |
| 1-, 2- and 3-shot steps share one file and one reported average | Filter by k; report per k and per app |
| Resume key ignores k, so runs with different k overwrite each other's progress | Include k in the key |
| Failed API calls are recorded as completed and never retried | Leave them unrecorded; retry on rerun |
| Temperature unset (server default, often 1) | 0 |
| No zero-shot prompts | Same prompts without demonstrations; queries repeated across k deduplicated |
| No request timeout | 180 s |
| Only `CLICK[x,y]` in original pixels, without spaces or decimals, is parsed | Accept spaces and decimals; optional 0–1000 grid (an adaptation to Qwen3-VL's output, not a bug fix; its effect is quantified by `analysis/strict_rescore.py`) |
