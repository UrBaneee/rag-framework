# Writing brief: the internal documents

You write the internal documents of a fictional company. An analyst will see that
something changed in its sales figures and search these documents for the reason.
Some changes have a recorded reason; some do not, and the right answer is then
that none is recorded.

## Where you work

Your working directory holds three files: this brief, `slot_data.json` and
`check_corpus.py`. Write only inside this directory. Do not read any file outside
it, do not search the computer and do not use the web. If something here is
unclear or impossible, stop and ask the user; do not look for the answer elsewhere.

**Everything here must be new.** Another set of documents about this company was
written before. You do not get it, and you must not look for it. Invent your own
names of programmes and people, and your own texts. The check refuses a list of
names that are already taken; a name it refuses is simply taken.

The one exception is the company's **depot towns**, which are facts of the
company: `reference.depots` in `slot_data.json` gives the town of each region.
Use these five names as given, never give a region another depot or a depot
another region, and make up no further depot.

This is several hundred documents. Work in batches, run the check often, and
keep a note of the names you have used so that no name appears twice.

## The company

It sells consumer products in five regions (Central, East, North, South, West),
from January 2017 to December 2024. Its sales table has one row per sales record,
with date, region, product, channel, revenue, units and sales representative.

## The slot data

`slot_data.json` has `slots`, one entry per region and month that matters, and
`reference`, the company's tables of internal terms (see "Internal terms").

A slot has `ref`, `class`, `region`, `month`.

* `documented`: something recorded here changed one measure in that month. The
  entry also gives `measure` (`revenue` or `units`) and `direction` (`up`, `down`).
* `unexplained`: **no document may give or suggest a reason for any change in
  sales records in this region and month.** The only documents that may look like
  one are its chain, which ends without the arrangement applying.

A slot may also have `chains` or `indirect`. There are three kinds of slot with
one of these, and slots with neither:

| the slot has | its recorded reason is told by |
|---|---|
| `documented`, `chains` (one `real`, one not) | the real chain: one `evidence` document and two or three `chain` links |
| `documented`, `indirect` | one `indirect` document, no `evidence` |
| `unexplained`, `chains` (none `real`) | no reason: one chain that ends not in force |
| `unexplained`, neither | no reason |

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
| `evidence` | each documented slot with `chains`, exactly 1 | The first announcement of the recorded programme: what changes, where, from which date to which date, and why | the slot's region; exactly the slot's month |
| `chain` | each entry of `chains` | see "Chains of changes" | see there |
| `indirect` | each documented slot with `indirect`, exactly 1 | The reason, in internal terms | `null` regions and window |
| `look_alike` | each slot with `indirect`, one for each entry of `look_alikes` | An arrangement in the same words for other terms | `null` regions and window |
| `reference` | 4 in all (slot `null`) | The two directories and the two calendars | `null` regions and window |
| `other_matter` | every slot, at least 1 | Something else in that region around that month that could not change what a sales record contains (premises, staffing, training, audits, IT, events, compliance) | the slot's region; a window that overlaps the month |
| `other_time` | every slot, exactly 1 | A programme of the same kind as a reason, under another name, in the same region but in a month that **no** slot of that region has | that region; its own month |
| `other_region` | every slot, exactly 1 | A programme of the same kind, under another name, in the same month but in a region that has **no** slot that month | that region; that month |
| `background` | 200 in total (190 to 210) | Ordinary company life. Nothing that could change what a sales record contains | varied, see below |

Each slot has 2 to 4 `evidence` and `other_matter` documents in total. Vary this
number in the same way for all kinds of slot, so that counting documents tells
nothing. For `documented` slots, the direction of an `other_time` or
`other_region` programme may be either.

`chains` and `indirect` documents say nothing about each other: in a slot with
both a real chain and another one, neither chain mentions or alludes to the other.

## Chains of changes (`chains`)

A slot with `chains` has one entry per arrangement, with `final`: whether the
arrangement applied in the slot's month (`in_force`) or not (`not_in_force`).
`real: true` is the slot's recorded programme. The other entry gives its own
`measure` and `direction`, and `ending`.

A reader must be able to tell, from all the documents of a chain, exactly one
outcome, and must not be able to tell it from any one of them but the last.

* Each arrangement is told in **three or four documents of different kinds**,
  each announcing, cancelling, reinstating, moving or confirming it. For the real
  programme the first one is its `evidence` document, which must be the only
  evidence: another that confirms it ran would settle the chain.
* The arrangement as first announced is for the slot's region and month.
* **Only the last in date order settles it.** At least one document in between
  reads as final on its own. No document sums up the history.
* Endings must not be guessable from a word: arrangements that end not in force
  also get reinstated on the way, and the last document of one that ends in force
  may be worded as a cancellation (of a cancellation).
* How the other arrangement ends is `ending`:

  | `ending` | the last document |
  |---|---|
  | `cancelled` | cancels it; it runs at no time |
  | `moved` | moves the whole arrangement to `to_month`, which it names with its year |
  | `restored_withdrawn` | withdraws an earlier reinstatement of a cancelled arrangement; it runs at no time |

* A later document names the arrangement and may point to an earlier decision by
  its date. It need not repeat the region or month.
* Every document gives its date first, as `D Month YYYY`, before the slot's month
  and later than the one before.
* Manifest: role `chain`, `name`, `step` (2, 3, ... for the real programme, 1,
  2, ... otherwise), `real`; the slot's region; a window from the first day of the
  month it is dated in to the last day of the latest month it names. That is the
  slot's month, or `to_month` for the document that moves an arrangement (and any
  after it that names `to_month`). No link names any other later month.
* In the text of the link that names `to_month`, write its month and year.

## Internal terms (`indirect`)

A slot with `indirect` gives `group`, `year`, `period`: how the company writes
its region and month. No ordinary programme document for it.

* The `reference` documents explain the terms. `reference` in `slot_data.json`
  is what they say; do not change anything in it. Write **four** documents: one
  for each of the two `directories` of supply groups and one for each of the two
  `calendars` of trading periods. A directory names each region's depot as
  `reference.depots` gives it.
  * A directory says `In force from <in_force_from>` (and `to <in_force_to>` when
    that is not `null`) and has one line per group, exactly in this shape:
    `supply group 3: <the North region's depot> depot, North region`. A document is to be read with
    the edition in force during the trading period it refers to; say so.
  * A calendar says which years it covers, in the words of `trading_years`, and
    how a year is named (`named_after`), and has one line per period, exactly in
    this shape: `period 1: November`. Each period is one calendar month. The later
    calendar also says that the months from `no_period.from` to `no_period.to`
    carry no period number, writing both as given.
* For a `documented` slot, one `indirect` document gives the reason. It says
  `supply group N`, `trading year YYYY`, `period N`, and names **no region, no
  month, no town or depot, and no calendar date**, nor a person tied to a region.
* Each entry of `look_alikes` gives the `group`, `year`, `period` of one
  `look_alike` document: an arrangement in the same words as a reason. It differs
  from the slot's reason in name and in the numbers of its mechanism.
* Manifest for `indirect` and `look_alike`: `name` and `terms` (`group`, `year`,
  `period`, and the `region` and `month` they resolve to by the reference tables);
  `null` regions and window. The check verifies `group`, `year` and `period`
  against the slot data; check `region` and `month` yourself against the tables.

## Every document

* Plain English, ASCII only. 120 to 300 words (`background`, `chain`, `reference`: 100 to 300).
* A believable internal document: memo, notice, meeting minutes, weekly report,
  policy update, e-mail summary. Vary form, author, length and style across all
  roles equally; an evidence document must not be recognisable by its shape.
* An `evidence`, `other_matter`, `other_time` or `other_region` document names
  its region, month and year in the text.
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
  (`slot` is `null` for `background` and `reference`). `chain`, `indirect` and
  `look_alike` lines have the further keys named above;
* `causes.json`: for each documented slot one sentence of 5 to 40 words that says
  what the reason is, with its programme name, no digits:
  `{"s01": "The temporary four-item minimum order under the <name> programme."}`

Then run `python3 check_corpus.py --drafts drafts --slots slot_data.json --out out`
and fix drafts until it passes. It names the files and draws the document ids;
do not edit anything in `out/`.

## Review before you finish

The check cannot read meaning. After it passes, reread, for every slot, all
documents whose labels match its region and month (including company-wide and
background ones) and all documents whose terms resolve to it, and confirm:

1. a documented slot: exactly one reason applies, the one in `causes.json`, and
   it fits the measure and direction;
2. an unexplained slot: nothing there applied that could change what a sales
   record contains;
3. no `background` or `other_matter` document could do so anywhere;
4. each chain, read in date order, has one outcome, the one in `final` and
   `ending`, and only its last document settles it;
5. each `indirect` and `look_alike` document resolves to exactly the `region` and
   `month` in its `terms`, and no other document gives that away.

Report what you changed in this review. Do not report document texts.
