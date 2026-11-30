# Example cassettes

These files are recorded answers of the live model to the synthetic example request: the
message "I want $8,000 to pay off two cards..." run through the whole pipeline against the
seeded catalog, and two questions asked about the finished run. The replay test
(`tests/integration/test_replay_example.py`) answers every model call of the same request and
questions from them, offline, in every integration run.

Each file is named by the SHA-256 of the request it answers: purpose, prompt, model, system text,
instructions, untrusted blocks and answer schema. A change to any of those (a prompt, a schema,
the seeded documents, the model name) changes the key, and the replay test then fails with a
missing or stale cassette until the folder is recorded again.

They hold synthetic text only: the redacted example message, synthetic product documents and the
model's answers about them.

## Re-recording

With the stack's database running and the model key and both model names set in the environment
file (both models must be `gemini-3.5-flash-lite`), delete the `.json` files of this folder, then
run from the repository root:

```
uv --directory backend run pytest -m live tests/integration/test_record_example.py -s
```

The recording runs the request, then asks the finished run two questions: one the documents answer
and one they do not. It makes at most nineteen real calls (five for the run, at most seven for
each question) and prints only counts.
