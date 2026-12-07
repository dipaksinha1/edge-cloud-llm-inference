# edge-cloud-llm-inference

This is my project for COSC 5756 Cloud Computing at Algoma University.

It compares three ways of running LLM inference: on a local machine (edge), on a cloud model, and a mix of both (hybrid). I run the same set of questions through each setup and compare accuracy, speed and memory use. I also test what happens when the network is slow.

## What it does

The test set has 200 questions: 100 math questions from GSM8K and 100 multiple choice questions from MMLU.

There are four strategies:

- `edge` - everything runs locally with Ollama. Models used: `qwen2.5:3b`, `qwen2.5:0.5b` and `llama3.2:1b`.
- `cloud` - everything goes to a cloud model through OpenRouter (`meta-llama/llama-3.3-70b-instruct`).
- `hybrid` - a small router first guesses how hard a question is. Easy ones stay local. For the unsure ones it checks the local answer a few times, and only sends the question to the cloud if it is still not confident.
- `random` - same as hybrid, but the questions sent to the cloud are picked at random. This is just a baseline to compare against hybrid.

For each question the program saves one row in a CSV file: how long it took, time to first token, tokens per second, memory used, where it ran (edge or cloud), and if the answer was right.

Tests are run two times: once on a normal network, and once on a slow network (about 200 ms extra delay and 5 Mbit/s speed limit).

## What you need

- Python 3.11 or newer
- About 6 GB free disk space for the local models
- Ollama, for the local models: https://ollama.com/download
- An OpenRouter API key, for the cloud model: https://openrouter.ai/settings/keys

If you only want to try the code, use the mock run below. It needs none of the above.

## Setup

Run these commands from the project folder.

1. Make a virtual environment and turn it on:

```
python3 -m venv .venv
source .venv/bin/activate
```

On Windows use `py -m venv .venv` and `.venv\Scripts\Activate.ps1`.

2. Install the project:

```
python -m pip install -e .
```

3. Start Ollama and download the local models:

```
ollama pull qwen2.5:3b
ollama pull qwen2.5:0.5b
ollama pull llama3.2:1b
```

4. Copy `.env.example` to `.env` and put your OpenRouter key in it:

```
cp .env.example .env
```

## Quick try (mock run)

This run uses fake data and a fake model, so it works offline and needs no API key:

```
python -m eclm.data --mock
python -m eclm.router train --edge-model qwen2.5:3b --mock
python -m eclm.run --all --network normal --mock
python -m eclm.analyze
```

## Full run

1. Build the question sets:

```
python -m eclm.data
```

2. Train the router:

```
python -m eclm.router train --edge-model qwen2.5:3b
```

This takes some time because it runs the local model on 300 practice questions.

3. Run all the strategies:

```
python -m eclm.run --all --network normal
```

4. For the slow network test, first slow down your network (see the note below), then run:

```
python -m eclm.run --all --network degraded
```

Turn the network limit off when this is done.

5. Make the summary and the graphs:

```
python -m eclm.analyze
```

If a run stops in the middle, just run the same command again. It skips the questions that are already done.

## Note on the slow network test

The `--network degraded` flag only changes the name of the output files. The network itself has to be slowed down outside the program, before the run.

- On Mac, I used the Network Link Conditioner tool, with 100 ms delay up and down and 5 Mbps speed up and down.
- On Linux, `tc netem` can do the same thing.
- On Windows, a tool called clumsy works.

Do not slow down localhost, because Ollama runs on localhost and the edge results would look worse than they really are. You can check the delay with `ping 8.8.8.8` before and after.

## Output files

- `data/` - the question sets
- `results/` - one CSV per run, plus `summary.csv` and `summary.md` after analysis
- `figures/` - the graphs made by the analyze step
- `models/` - the trained router file

## Common problems

- Ollama is not running: start the Ollama app, or run `ollama serve`.
- Model not found: run `ollama pull` for that model again.
- API key error: check that `.env` has the right OpenRouter key, with no spaces or quotes around it.
- Out of cloud credit: add credit on OpenRouter, then run the same command again.
- Router not trained: run the router train command before the hybrid run.
