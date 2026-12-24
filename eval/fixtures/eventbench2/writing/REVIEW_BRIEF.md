# Review brief: development documents

A fictional company sells consumer products in five regions (Central, East,
North, South, West). Its internal documents were written so that an analyst can
find the reason for some changes in the sales figures, and finds that none is
recorded for others. You check that the documents do exactly that. You did not
write them; do not rewrite or edit anything.

## Where you work

Your working directory holds this brief, `documents/` (one `.txt` per document),
`slot_data.json` and `causes.json`. Write only `findings.jsonl` and nothing
outside this directory. Do not read any file outside it, do not search the
computer and do not use the web. If something is unclear, ask the user.

## What you are given

`slot_data.json` lists region and month pairs ("cells"):

* `documented`: one reason changed `measure` (`revenue` or `units`) in
  `direction` (`up` or `down`) there. `causes.json` states that reason.
* `unexplained`: no document may give or suggest a reason for any change there.

Some cells also have `void`: there, one document announces an arrangement of the
given `measure` and `direction`, and another says that it never took effect
(`cancelled`; `postponed` to `to_month`; or `corrected`, meaning it was for
`to_region`). Neither counts as a reason, and the announcing document is not a
finding **provided the other leaves no doubt**. It is one if the two are not
clearly about the same arrangement, or if a careful reader of both could still
think it applied in that cell.

A change lasts one calendar month, covers all products and channels of one
region, and changes what **each sales record** contains, not how many records
there are.

* `revenue`: unit prices stay the same; the number of items in each order
  changes, so order value and item count move together (quantity limits, case
  sizes, allocation, buy-in-multiples). A price change or discount does not fit.
* `units`: order value stays the same; the number of items supplied for it
  changes (pack size, free extra items, items removed from a kit).

## What to do

Read **every** document, one by one. For each, ask: does it describe anything
that could change what a sales record contains? If it does, note from its text
which region or regions and which period, including open-ended or company-wide
ones, and compare that with every cell. Such a document about a region and month
that is **not** in the list is expected and is not a finding.

Cells with `chains`: an arrangement is told in several dated documents and only
the last in date order says whether it applied. Put them in order. Report it if
two readings are possible, if a single document other than the last settles it,
or if the outcome differs from `final`. Arrangements ending `not_in_force` are
not findings.

Cells with `indirect`: documents name a supply group, trading year and period;
other documents translate them. Translate every such document yourself. The one
for the cell (`group`, `year`, `period`) must fit it exactly; the others must
fall on other cells. Report any second reading.

For every cell with `void`, check that both documents exist: an announcement that
reads as in force, with no sign that it was later voided, and a document of
another kind, dated before the first day, that names the arrangement, region and
month and says which of the three happened. Where the entry has
`record: buried`, that document is about other matters and says it in one or two
sentences; those sentences alone must give the arrangement's name, region,
original month and outcome, and a reader who finds them must have no doubt. Where it moved to another month or
region, check that it contradicts nothing there. In a `documented` cell neither
may mention the recorded programme.

Then, for every `documented` cell, check that at least one document gives the
reason in `causes.json` for that region and month, clearly enough that a reader
could state it, with dates that cover that month and no other.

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
| `void_missing` | a cell with `void` lacks the announcement or the document that voids it; `file` is `null` or the one found |
| `void_unclear` | the pair leaves doubt that the arrangement did not apply, or does not fit its `void` entry |
| `chain_unclear` | the order or the outcome of a chain can be read two ways, or does not match `final` |
| `terms_unclear` | internal terms cannot be translated in exactly one way, or a document gives away its region or month |
| `reveals_setup` | wording that shows which documents are planted, or what the right answer is |

When in doubt, report it and say why. Finish by telling the user how many
documents you read and how many findings of each kind there are. Do not quote
document texts in that message.
