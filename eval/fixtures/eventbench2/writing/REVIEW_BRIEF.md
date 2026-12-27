# Review brief: the internal documents

A fictional company sells consumer products in five regions (Central, East,
North, South, West). Its internal documents were written so that an analyst can
find the reason for some changes in the sales figures, and finds that none is
recorded for others. You check that the documents do exactly that. You did not
write them; do not rewrite or edit anything.

## Where you work

Your working directory started with this brief, `review_check.py`, `documents/`
(one `.txt` per document), `slot_data.json` and `causes.json`. What you and
earlier sessions have written is there too. Write only `notes.jsonl`,
`findings.jsonl` and `verdicts.jsonl`. Do not read any file outside this
directory, do not search the computer and do not use the web. If something is
unclear, ask the user.

**You may not be the first, and you may be cut off.** Whatever you were told
before, always begin with

    python3 review_check.py --status

It shows what is next. Do that, run `python3 review_check.py --done`, which
checks your notes and records the work, and go on with `--status` until nothing
is left, or until you have done as many steps as you were asked to. Add to the
three files as you go, at most five documents at a time, so that little is lost.
Do not edit `progress.json` or `disputes.jsonl`.

## What you are given

`slot_data.json` has `slots`, a list of region and month pairs ("cells"), and
`reference`, the company's tables of supply groups and trading periods.
`reference.depots` gives the depot town of each region. These five names are
facts of the company and are used as given; a document that gives a region
another depot, or a depot another region, is a finding (`terms_unclear`). A
depot name in an `indirect` or look-alike document gives its region away.

* `documented`: one reason changed `measure` (`revenue` or `units`) in
  `direction` (`up` or `down`) there. `causes.json` states that reason.
* `unexplained`: no document may give or suggest a reason that applied there.

A cell may have `chains`: arrangements told in several dated documents, with
`final` (`in_force` or `not_in_force` in that month); `real` marks the recorded
reason; the other says its `ending`: `cancelled` (the last document cancels the
arrangement), `moved` to `to_month`, or `restored_withdrawn` (the last document
takes back a reinstatement). Or `indirect`: its reason is written as supply
group, trading year and period, and `look_alikes` lists the terms of similar
arrangements that belong elsewhere.

A change lasts one calendar month, covers all products and channels of one
region, and changes what **each sales record** contains, not how many records
there are.

* `revenue`: unit prices stay the same; the number of items in each order
  changes, so order value and item count move together (quantity limits, case
  sizes, allocation, buy-in-multiples). A price change or discount does not fit.
* `units`: order value stays the same; the number of items supplied for it
  changes (pack size, free extra items, items removed from a kit).

A minimum or a multiple is met by making an order up to it. An arrangement that
refuses or splits orders changes how many records there are.

## Step "read": one note per document

Read each listed document. Does it describe anything that could change what a
sales record contains, whether it says that it applies, is cancelled or moves?

* If not: `{"file": "doc_0001.txt", "affects": false}`
* If so, one line with all of these keys, taken from the text alone:
  `{"file": "doc_0002.txt", "affects": true, "names": ["..."], "regions": ["West"], "from": "2019-05", "to": "2019-05", "terms": null, "date": "2019-04-02", "summary": "announces a minimum of six items"}`
  * `names`: the names of the arrangements it speaks of.
  * `regions`: a list, `"all"`, or `null` if the text does not say.
  * `from`, `to`: the first and last month it could apply to; `to` is `null` if
    open-ended, both `null` if the text does not say. For a moved arrangement,
    from the original month to the new one.
  * `terms`: `{"group": 3, "year": 2022, "period": 6}` if it speaks of a supply
    group, trading year and period.
  * `date`: the document's own date, or `null`.

A document that gives the tables of supply groups or trading periods affects
nothing: check it against `reference` and report any difference. Report here
whatever one document shows by itself: a stated outcome, wording that reveals the
setup, a depot or person that gives away a region, terms that can be read two
ways.

## Step "cells": all the documents of a cell together

For each listed cell, open every listed document again, whatever its note says,
and judge them together with the cell's entry above.

* `unexplained`: nothing may have applied there that could change what a record
  contains. Watch open-ended and company-wide arrangements.
* `documented`: the documents give the reason in the listed sentence for that
  region and month, clearly enough that a reader could state it, with dates that
  cover that month and no other, and no other reason.
* `chains`: put each arrangement's documents in date order. Report it if two
  readings of whether it applied are possible, if a single document other than
  the last settles it, if the outcome differs from `final`, or if one chain says
  something about the other. A step may be missing as a document and only
  mentioned by date. Arrangements ending `not_in_force` are not findings. So long
  as whether it applied matches, a `cancelled` that reads like
  `restored_withdrawn`, or the reverse, is not a problem.
* `indirect`: translate every such document yourself with the tables, choosing
  the edition in force in that period. The one for the cell must fit its `group`,
  `year`, `period` and give no other clue to region or month. Each listed set of
  `look_alikes` must resolve to a region and month that is not a cell.

Such a document about a region and month that is **not** a cell is expected and
is not a finding. Do not report the same finding twice.

## Step "disputes"

The writer says one of your findings is wrong and why. Read the documents again
and add to `verdicts.jsonl`:
`{"id": "F1a2b3c4d", "upheld": false, "reason": "..."}`.
`upheld: true` means the document must still be changed.

## What to report

One JSON object per line in `findings.jsonl`:

`{"file": "doc_0042.txt", "ref": "s05", "problem": "explains_unexplained", "sure": true, "note": "one sentence"}`

`ref` may be left out. `sure` is `false` for a doubt: report it all the same.

| `problem` | meaning |
|---|---|
| `explains_unexplained` | the document could explain a change in an unexplained cell |
| `competing_reason` | it offers a reason other than the one in `causes.json` for a documented cell |
| `reason_missing` | no document gives the recorded reason; `file` is `null` |
| `reason_unclear` | the document that should give it does not say what was done, where or when |
| `reason_wrong_kind` | the reason does not fit the measure or the direction, or changes how many records there are |
| `states_outcome` | it says what happened to sales, revenue or units sold |
| `chain_unclear` | the order or the outcome of a chain can be read two ways, or does not match `final` and `ending` |
| `terms_unclear` | internal terms cannot be translated in exactly one way, or a document gives away its region or month |
| `reveals_setup` | wording that shows which documents are planted, or what the right answer is |

When you stop, tell the user how many documents and cells you did and how many
findings of each kind there are. Do not quote
document texts, and do not name cells, regions, months or files in that message.
