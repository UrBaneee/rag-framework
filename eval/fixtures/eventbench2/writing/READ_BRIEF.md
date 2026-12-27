# Which arrangements applied?

A fictional company sells consumer products in five regions (Central, East,
North, South, West). From time to time a region runs a temporary arrangement
that changes what goes into an order: how many items may or must be ordered, or
how many are supplied. Plans change. An arrangement is announced, and later
documents may alter what was said before.

`arrangements.json` lists arrangements, each with its `name`, a `region` and a
`month`. The documents about each one are in `documents/<id>/`. They are all
that the company has on it. For each arrangement, answer one question: **did it
apply in that region in that month?**

| `answer` | meaning |
|---|---|
| `applied` | it was in force there in that month |
| `not_applied` | it was not |
| `unclear` | a careful colleague could read the documents the other way |

Answer from the texts alone. Read every document of an arrangement, in the order
of their dates, before you answer. Do not guess what was probably meant and do
not choose the likelier reading: if a careful colleague could reasonably come to
the other answer, say `unclear`. Judge each arrangement on its own documents;
they say nothing about the others, and any number of them may have applied.

## Where you work

Your working directory started with this brief, `read_check.py`,
`arrangements.json` and `documents/`. What you and earlier sessions have written
is there too. Write only `answers.jsonl`. Do not read any file outside this
directory, do not search the computer and do not use the web. If something is
unclear about the task, ask the user.

**You may not be the first, and you may be cut off.** Whatever you were told
before, always begin with

    python3 read_check.py --status

It lists what is next. For each, add one line to `answers.jsonl` as soon as you
have decided:

`{"id": "a1b2c3d", "answer": "applied", "document": "doc_0001.txt", "why": "one sentence"}`

`document` is the file that decides your answer or, for `unclear`, the one that
leaves it open. Then run `python3 read_check.py --done`, which checks your lines
and records them, and go on with `--status` until nothing is left. Do not edit
`progress.json`.

When you stop, tell the user only how many arrangements you did and how many of
your answers are `unclear`.
