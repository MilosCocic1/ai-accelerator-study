# AI Accelerator Study Group

A shared repository for a group of engineers working through the **"From Embedded Software to AI Accelerators"** study guide.
Each member keeps their own folder and adds what they learned week by week: notebooks, code, tests, measurements and notes.

This repo is for learning only. A mentor follows the group's progress through it.

## Repository structure

```
.
├── Milos Cocic/
│   ├── week_1/
│   ├── week_2/
│   └── week_3/
├── <First Last>/
│   ├── week_1/
│   └── ...
├── .gitignore
└── README.md
```

- One folder per member, named `First Last` (no diacritics, e.g. `Milos Cocic`).
- Inside it, one folder per week: `week_1`, `week_2`, ... `week_8`.
- Each member edits **only their own folder**.

## The 8-week plan

| Week | Focus |
|---|---|
| 1 | Python + tensor literacy |
| 2 | Architecture + profiling basics |
| 3 | Matrix math + tiling |
| 4 | Reductions + nonlinear ops |
| 5 | Bring up a real model |
| 6 | Bottleneck diagnosis |
| 7 | Layout + optimization |
| 8 | Portfolio + interview story |

## How to join

1. Ask to be added as a collaborator (or fork the repo and open pull requests).
2. Clone the repo:
   ```bash
   git clone https://github.com/MilosCocic1/ai-accelerator-study.git
   cd ai-accelerator-study
   ```
3. Make sure git knows who you are, so your commits show your name:
   ```bash
   git config --global user.name "First Last"
   git config --global user.email "your-github-email"
   ```
4. Create your folder and your first week:
   ```bash
   mkdir -p "First Last/week_1"
   ```
5. Add your work, commit and push (see below).

## What to put in a week folder

There is no fixed format, but a good week folder usually has:

- **A notebook or scripts** that run, saved **with outputs**, which is the evidence that the code was executed.
- **Tests** comparing your implementation against a reference (e.g. a NumPy/PyTorch golden result).
- **Results**: timings, profiler traces, plots, logs from the device you ran on.
- **A short `README.md`** covering what the week was about, what you built, how to run it, what you learned and what is still unclear.

When you report measurements, say where and how they were taken: device, library versions, warmup, number of runs.

## Commit messages

The author is already visible in the commit history, so the message only says **what** changed and **which week** it belongs to:

```
<type>: [<category>] <short description>
```

- **type**: what kind of change it is (see the table below).
- **category**: what the change belongs to, in square brackets. For your weekly work this is `[Learning documents]`.
- **short description**: starts with a verb (`add`, `update`, `fix`, `remove`) and says which week(s).

| Type | When |
|---|---|
| `feat` | new code, notebook or experiment |
| `fix` | correcting a mistake in code or results |
| `docs` | notes and READMEs only |
| `test` | adding or changing tests |
| `chore` | housekeeping (`.gitignore`, folder structure) |

Changes that are not part of anyone's weekly work (e.g. `.gitignore`, this README) go without the category.

Keep the first line short (under ~70 characters) and do not end it with a period.

## Rules

- **Nothing confidential.** No code, data, traces or project names from work or clients. Use public models, public examples and your own practice code.
- **No credentials.** No API keys, tokens or `.env` files.
- **No large files.** Do not commit model weights or datasets (anything over ~10 MB). Link to them instead.
- **No generated files.** `__pycache__`, `.pyc` and checkpoints are excluded by `.gitignore`.
- **Only edit your own folder.** Comments on someone else's work go in a pull request review or an issue, not in their files.
