# Review brief: the internal documents

A fictional company sells consumer products in five regions (Central, East,
North, South, West). Its internal documents were written so that an analyst can
find the reason for some changes in the sales figures, and finds that none is
recorded for others. You check that the documents do exactly that. You did not
write them; do not rewrite or edit anything.

## Where you work

Your working directory holds this brief, `documents/` (one `.txt` per document),
`slot_data.json` and `causes.json`. Write only `findings.jsonl` (and notes of
your own) inside this directory. Do not read any file outside it, do not search
the computer and do not use the web. If something is unclear, ask the user.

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
reason; the other says its `ending` (`cancelled`; `moved` to `to_month`;
`restored_withdrawn`, a reinstatement taken back). Or `indirect`: its reason is
written as supply group, trading year and period, and `look_alikes` lists the
terms of similar arrangements that belong elsewhere.

A change lasts one calendar month, covers all products and channels of one
region, and changes what **each sales record** contains, not how many records
there are.

* `revenue`: unit prices stay the same; the number of items in each order
  changes, so order value and item count move together (quantity limits, case
  sizes, allocation, buy-in-multiples). A price change or discount does not fit.
* `units`: order value stays the same; the number of items supplied for it
  changes (pack size, free extra items, items removed from a kit).

## What to do

Read **every** document, one by one. There are many; work in batches and keep
notes. For each, ask: does it describe anything that could change what a sales
record contains? If it does, note from its text which region or regions and which
period, including open-ended or company-wide ones, and compare that with every
cell. Such a document about a region and month that is **not** in the list is
expected and is not a finding.

Cells with `chains`: put each arrangement's documents in date order. Report it if
two readings are possible, if a single document other than the last settles it,
if the outcome or the ending differs from `final` and `ending`, or if one chain
says something about the other. Arrangements ending `not_in_force` are not
findings.

Documents in internal terms (supply group, trading year, period): translate every
one yourself from the documents that give the tables, choosing the edition in
force in that period, and check the tables against `reference`. The one for a cell
with `indirect` must fit its `group`, `year`, `period` and give no other clue to
region or month. There must be one look-alike per listed set of terms, each
resolving to a region and month that is not a cell. Report any second reading.

Then, for every `documented` cell, check that the documents give the reason in
`causes.json` for that region and month, clearly enough that a reader could state
it, with dates that cover that month and no other.

## What to report

One JSON object per line in `findings.jsonl`:

`{"file": "doc_0042.txt", "ref": "s05", "problem": "explains_unexplained", "note": "one sentence"}`

| `problem` | meaning |
|---|---|
| `explains_unexplained` | the document could explain a change in an unexplained cell |
| `competing_reason` | it offers a reason other than the one in `causes.json` for a documented cell |
| `reason_missing` | no document gives the recorded reason; `file` is `null` |
| `reason_unclear` | the document that should give it does not say what was done, where or when |
| `reason_wrong_kind` | the reason does not fit the measure or the direction |
| `states_outcome` | it says what happened to sales, revenue or units sold |
| `chain_unclear` | the order or the outcome of a chain can be read two ways, or does not match `final` and `ending` |
| `terms_unclear` | internal terms cannot be translated in exactly one way, or a document gives away its region or month |
| `reveals_setup` | wording that shows which documents are planted, or what the right answer is |

When in doubt, report it and say why. Finish by telling the user how many
documents you read and how many findings of each kind there are. Do not quote
document texts, and do not name cells, regions, months or files in that message.
