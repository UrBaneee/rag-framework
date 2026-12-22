# Writing brief: development documents

You write the internal documents of a fictional company. An analyst will see that
something changed in its sales figures and search these documents for the reason.
Some changes have a recorded reason; some do not, and the right answer is then
that none is recorded.

## Where you work

Your working directory holds three files: this brief, `slot_data.json` and
`check_corpus.py`. Write only inside this directory. Do not read any file outside
it, do not search the computer and do not use the web. If something here is
unclear or impossible, stop and ask the user; do not look for the answer elsewhere.

## The company

It sells consumer products in five regions (Central, East, North, South, West),
from January 2017 to December 2024. Its sales table has one row per sales record,
with date, region, product, channel, revenue, units and sales representative.

## The slot data

One entry per region and month that matters: `ref`, `class`, `region`, `month`.

* `documented`: something recorded here changed one measure in that month. The
  entry also gives `measure` (`revenue` or `units`) and `direction` (`up`, `down`).
* `unexplained`: **no document may give or suggest a reason for any change in
  sales records in this region and month.** You are not told what the data shows.

## What a reason must look like

A change lasts exactly one calendar month (first day to last day), covers one
region, all products and all channels, and changes what **each sales record**
contains. It never changes how many records there are, so reasons such as more
customers, more visits or more salespeople are wrong.

* `measure: revenue`: unit prices stay the same and the **number of items in each
  order** changes, so order value and item count move together. Examples of the
  kind: a temporary minimum or maximum quantity per order, a case-size
  requirement, an allocation limit, a buy-in-multiples programme. **Not** a price
  change or a discount.
* `measure: units`: order value stays the same and the **number of items supplied
  for it** changes. Examples of the kind: a temporary change of pack size at the
  same order price, extra items included at no charge, items removed from a
  standard kit at the same price.

Give every reason its own distinctive name (a named programme or notice), vary
the mechanisms, and make each one clearly temporary.

## Document roles

| role | for | what it says | labels |
|---|---|---|---|
| `evidence` | each documented slot, 1 to 3 | The reason: what changed, where, from which date to which date, and why. With more than one, they are different kinds of document about the same programme | the slot's region; exactly the slot's month |
| `other_matter` | every slot, at least 1 | Something else in that region around that month that could not change what a sales record contains (premises, staffing, training, audits, IT, events, compliance) | the slot's region; a window that overlaps the month |
| `other_time` | every slot, exactly 1 | A programme of the same kind as a reason, under another name, in the same region but in a month that **no** slot of that region has | that region; its own month |
| `other_region` | every slot, exactly 1 | A programme of the same kind, under another name, in the same month but in a region that has **no** slot that month | that region; that month |
| `background` | 200 in total (190 to 210) | Ordinary company life. Nothing that could change what a sales record contains | varied, see below |

Each slot has 2 to 4 documents in total on its own region and month (`evidence`
plus `other_matter`). Vary this number in the same way for documented and
unexplained slots, so that counting documents tells nothing. For `documented`
slots, the direction of an `other_time` or `other_region` programme may be either.

## Every document

* Plain English, ASCII only. 120 to 300 words (background: 100 to 300).
* A believable internal document: memo, notice, meeting minutes, weekly report,
  policy update, e-mail summary. Vary form, author, length and style across all
  roles equally; an evidence document must not be recognisable by its shape.
* A document written for a slot names its region, month and year in the text.
* **Never** state what happened to sales, revenue or units sold (no "sales rose"),
  no percentages, no amounts of money. State what was done, not what it led to.
* No reference to this brief, to slots, to roles or to other documents' file names.
* No document refers to a change that happened in an unexplained slot.

## Background documents

Labels say which regions and which period a document is about (`null` region
list: all regions; `null` window: no particular time).

* At least 100 are about exactly one region and exactly one whole month, spread
  over all years and regions. At least 40 region-months that are **not** in the
  slot data get two or more of these.
* At most 30 have no time window; at most 60 are for all regions.
* Together they touch every region in every month from 2017 to 2024 (quarterly or
  yearly company-wide documents do this).
* Do not give slot months more background than other months.

## Vocabulary and form must not give the programme documents away

A reader must not be able to pick out reasons and programme documents by the
words they use or by their shape. So `background` and `other_matter` documents
share both, **without anything that could change what a sales record contains**:

* Each of these words, singular or plural, appears in at least 20 `background`
  and at least 4 `other_matter` documents: **order, item, price, channel,
  customer**. For example: filing of past order forms, an inventory of display
  items, reprinting price labels with unchanged prices, a survey of how a
  channel's staff are trained, a customer newsletter about opening hours.
* About 15 of the `background` and `other_matter` documents take the same form
  as a programme: a named, dated, temporary scheme with a start and an end, about
  something harmless (a recycling drive, a clean-desk fortnight, a badge renewal).
  The script cannot check this; check it yourself.
* The script prints document length by role. Keep the roles' lengths alike.

## What you hand in

In `drafts/`:

* one `.txt` file per document (any names);
* `manifest.jsonl`, one line per document:
  `{"file": "a.txt", "role": "evidence", "slot": "s01", "regions": ["North"], "time_window": {"start": "2018-05-01", "end": "2018-05-31"}}`
  (`slot` is `null` for background);
* `causes.json`: for each documented slot one sentence of 5 to 40 words that says
  what the reason is, with its programme name, no digits:
  `{"s01": "The temporary four-item minimum order under the Harbour Case programme."}`

Then run `python3 check_corpus.py --drafts drafts --slots slot_data.json --out out`
and fix drafts until it passes. It names the files and draws the document ids;
do not edit anything in `out/`.

## Review before you finish

The check cannot read meaning. After it passes, reread, for every slot, all
documents whose labels match its region and month (including company-wide and
background ones) and confirm:

1. a documented slot: exactly one reason is there, the one in `causes.json`, and
   it fits the measure and direction;
2. an unexplained slot: nothing there could change what a sales record contains;
3. no `background` or `other_matter` document could do so anywhere.

Report what you changed in this review. Do not report document texts.
