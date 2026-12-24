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
  The one exception is a `void_notice` whose `void_record` says that it never
  took effect.

Some entries, of either class, also have `void`: an arrangement that was
announced for that region and month and never took effect. It gives `kind`
(`cancelled`, `postponed` or `corrected`), the `measure` and `direction` of the
arrangement and, for the last two, `to_month` or `to_region`; `record: buried`
asks for the harder form of the record. These say what to write and nothing
else: draw no conclusion from them about the data.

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
| `void_notice` | each slot with `void`, exactly 1 | A formal notice of a temporary arrangement of the kind `void` names, written as in force | the slot's region; exactly the slot's month |
| `void_record` | each slot with `void`, exactly 1 | Another kind of document that says the arrangement was cancelled, moved or addressed to the wrong region | see "Arrangements that never took effect" |
| `background` | 200 in total (190 to 210) | Ordinary company life. Nothing that could change what a sales record contains | varied, see below |

Each slot has 2 to 4 documents in total on its own region and month (`evidence`
plus `other_matter`). Vary this number in the same way for documented and
unexplained slots, so that counting documents tells nothing. For `documented`
slots, the direction of an `other_time` or `other_region` programme may be either.

## Arrangements that never took effect

A reader must connect the two documents: the notice alone looks like the reason,
and the record shows that it is not. The difficulty lies in that step only. If a
careful reader of both could still think the arrangement applied, or could doubt
which arrangement the record means, the pair is wrong.

The notice:

* reads as any notice in force, with its mechanism, dates, coverage and cause,
  and has **no** sign that it might not happen (no "planned", "provisional",
  "subject to");
* changes its slot's `measure` in its `direction`;
* names its arrangement, region, month and year.

The record:

* is an ordinary document of another kind than its notice, **dated before the
  first day** of the arrangement;
* names the arrangement by the same name, the region and the original month, and
  says plainly that nothing of it applied (will apply) in that region in that month;
* gives no other reason for anything, and need not repeat the mechanism.

| `kind` | what the record says | its labels |
|---|---|---|
| `cancelled` | the arrangement is cancelled and will not run at all | the slot's region; exactly the slot's month |
| `postponed` | the **whole** arrangement moves to `to_month`, which it names with its year | the slot's region; first day of the slot's month to last day of `to_month` |
| `corrected` | the notice named the wrong region; it was meant for `to_region`, which it names | both regions, sorted; exactly the slot's month |

### `record: buried`

The record must be hard to come across and impossible to misread.

* It is an ordinary document of 250 to 300 words about other matters. Its title,
  its opening and its main content have nothing to do with orders.
* **One or two sentences**, in the middle or later, state the voiding. Those
  sentences by themselves give the arrangement's name, the region (both, if
  `corrected`), the original month and year, and the outcome (for `postponed`,
  the new month and year too). The name appears nowhere else in the document.
  No "as discussed", no "that scheme": nothing is left to be guessed.
* It carries its date, in a month before the arrangement's. Its time window
  starts on the first day of that month and ends on the last day of the original
  month (`cancelled`, `corrected`) or of `to_month` (`postponed`). Regions are as
  in the table above.
* Do not make the sentences vaguer to hide them better. The difficulty is where
  they are, never what they say.

Vary the wording and where in the record the voiding is stated: it may be one
item of minutes, a paragraph of a weekly report, an answer in a list of
questions, a postscript. Vary it among pairs, too, so that no shape shows which
documents belong to such a pair. In a `documented` slot, neither document may
mention or allude to the recorded programme. The arrangement's name appears in
these two documents only.

## Chains of changes (`chains`)

A slot with `chains` has one entry per arrangement, with `final`: whether the
arrangement applied in the slot's month (`in_force`) or not (`not_in_force`).
`real: true` is the slot's recorded programme.

* Each arrangement is told in **three or four documents of different kinds**,
  each announcing, cancelling, reinstating, moving or confirming it. For the
  real programme the first one is its `evidence` document, which must be the
  only evidence: another that confirms it ran would settle the chain.
* **Only the last in date order settles it.** At least one document in between
  reads as final on its own. No document sums up the history.
* Endings must not be guessable from a word: arrangements that end not in force
  also get reinstated on the way, and the last document of one that ends in
  force may be worded as a cancellation (of a cancellation).
* A later document names the arrangement and may point to an earlier decision by
  its date. It need not repeat the region or month.
* Every document gives its date first, as `D Month YYYY`, before the slot's
  month and later than the one before.
* Manifest: role `chain`, `name`, `step` (2 onwards for the real programme, 1
  onwards otherwise), `real`; the slot's region; a window from the first day of
  the month it is dated in to the last day of the latest month it names.

## Internal terms (`indirect`)

A slot with `indirect` gives `group`, `year`, `period`: how the company writes
its region and month. No ordinary programme document for it.

* `reference` documents (slot `null`) explain the terms: a directory of supply
  groups that changes over the years and a calendar of trading periods whose
  numbers do not follow calendar months. Each period is exactly one month.
* For a `documented` slot, one `indirect` document gives the reason. It says
  `supply group N`, `trading year YYYY`, `period N`, and names **no region, no
  month, no town and no calendar date**, nor a person tied to a region.
* `look_alikes` says how many `look_alike` documents to write: arrangements in
  the same words that resolve to a region and month that are no slot. Differ in
  name and in the numbers of the mechanism.
* Manifest: `name` and `terms` (`group`, `year`, `period` and the `region` and
  `month` they resolve to). All three roles have `null` regions and window.

## Every document

* Plain English, ASCII only. 120 to 300 words (background: 100 to 300).
* A believable internal document: memo, notice, meeting minutes, weekly report,
  policy update, e-mail summary. Vary form, author, length and style across all
  roles equally; an evidence document must not be recognisable by its shape.
* A document written for a slot names its region, month and year in the text.
* **Never** state what happened to sales, revenue or units sold (no "sales rose"),
  no percentages, no amounts of money. State what was done, not what it led to.
* No reference to this brief, to slots, to roles or to other documents' file names.
* No document refers to a change that happened in an unexplained slot (the two
  documents of a `void` arrangement describe one that did not happen).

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
  (`slot` is `null` for background). A `void_notice` and `void_record` line has
  one more key, `name`, the arrangement's name, the same on both;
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
3. no `background` or `other_matter` document could do so anywhere;
4. a slot with `void`: apart from that, the notice is the only other thing that
   looks like a reason, and its record leaves no doubt that it did not apply.
   In the month or region it moved to, it contradicts no programme there.

Report what you changed in this review. Do not report document texts.
