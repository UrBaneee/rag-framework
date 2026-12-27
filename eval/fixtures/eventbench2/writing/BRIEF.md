# Writing brief: the internal documents

You write the internal documents of a fictional company. An analyst will see that
something changed in its sales figures and search these documents for the reason.
Some changes have a recorded reason; some do not, and the right answer is then
that none is recorded.

## Where you work

Your working directory started with three files: this brief, `slot_data.json`
and `check_corpus.py`. What you and earlier sessions have written is there too.
Write only inside this directory. Do not read any file outside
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

This may be several hundred documents, written over several sessions. **You may
not be the first, and you may be cut off.** Everything the next session needs is
in this directory, so start as "Batches" says, whatever you were told before.

## Batches

`batches` in `slot_data.json` splits the work: each batch names its `slots`, the
number of `reference` documents and its `background` entries, about 40 documents
at most. Always begin here:

    python3 check_corpus.py --drafts drafts --slots slot_data.json --status

It prints the next batch and, for each of its slots, how many documents of each
role are there and how many are wanted. Numbers above zero mean an earlier
session was cut off in this batch: read what is there, keep what is whole and
good, rewrite what is not (remove a broken line of `manifest.jsonl`, and see
that the file ends with a newline before you add to it), and write the rest. For
a chain that was cut off,
read all its documents first and finish it so that only the last settles it.

For each batch, in order:

1. Before writing, read `names.txt` (the programme names taken so far) and
   `cast.txt` (people and everyday schemes), if they exist. Give every new
   programme a name that is not in `names.txt`.
2. Write in groups of at most five documents: for each, save the file and add its
   line to `drafts/manifest.jsonl` right away, and add to `drafts/causes.json`
   the sentence of a documented slot, before you start the next group. A batch
   with no documented slot needs no sentence. Add every person you name, with job
   and region, and every everyday scheme, to `cast.txt`, one line each. The same
   job is held by the same person unless a document says it changed hands.
3. Run `python3 check_corpus.py --drafts drafts --slots slot_data.json --batch N`
   and fix until it passes. It checks every document written so far; the figures
   it prints about the whole set are progress, not failures.
4. Review the batch by meaning (see "Review").
5. Run the same command with `--done`. It records the batch in `progress.json`
   and the names in `names.txt`. Do not edit these two files.

Never start a batch before the one before it is recorded. Unless you were asked
for a number of batches, go on until all are recorded, then do "At the end".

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
  change or a discount. Where an order is below a minimum or between multiples,
  say that it is **made up** to the required number: never refused, and never
  split into several orders, which would change the number of records.
* `measure: units`: order value stays the same and the **number of items supplied
  for it** changes. Examples of the kind: a temporary change of pack size at the
  same order price, extra items included at no charge, items removed from a
  standard kit at the same price (one item fewer is enough).

Never state how many items a pack, case or kit **normally** holds as a rule of
the company. Say how the number changes against what the label or list says
(two fewer than the number on the label), with examples if you like.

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
| `background` | each entry of the batches | Ordinary company life. Nothing that could change what a sales record contains | those of its entry |

An `other_time` or `other_region` programme must also stay clear of every month
that an arrangement moves to (`to_month`, in its region) and of every region and
month that a `look_alike` in `slot_data.json` resolves to.

How many documents of each role a slot gets is given: `documents` in the slot,
and `links` in each entry of `chains` for its `chain` documents. Write exactly
those. For `documented` slots, the direction of an `other_time` or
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

* A step need not have a document of its own: a later document may mention it
  with its date. With three documents, an arrangement that ends `moved` may be
  reinstated and moved by the last one.
* Each arrangement is told in **three or four documents of different kinds**
  (`links` of them are `chain` documents),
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
  | `cancelled` | cancels the arrangement itself; it runs at no time |
  | `moved` | moves the whole arrangement to `to_month`, which it names with its year |
  | `restored_withdrawn` | withdraws an earlier reinstatement, as such; it runs at no time |

  Before the last document, either kind may have been cancelled and reinstated.
  The two differ only in what the last document takes back.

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
* The `evidence` document of a chain carries its date, `D Month YYYY`, before the
  slot's month, as the first full date in its text.
* **Never** state what happened to sales, revenue or units sold (no "sales rose"),
  no percentages, no amounts of money. State what was done, not what it led to.
* No reference to this brief, to slots, to roles or to other documents' file names.
* No document refers to a change that happened in an unexplained slot.

## Background documents

Each entry of a batch's `background` is one document. Its file is `<id>.txt`
(`b017.txt`) and its manifest labels are exactly the entry's `regions` and
`time_window` (`null` region list: all regions; `null` window: no particular
time). The text is about those regions and that period.

* `words`: the document uses each of these words, singular or plural.
* `scheme: true`: it takes the same form as a programme (see below).

## Vocabulary and form must not give the programme documents away

A reader must not be able to pick out reasons and programme documents by the
words they use or by their shape. So `background` and `other_matter` documents
share both, **without anything that could change what a sales record contains**:

* The words are **order, item, price, channel, customer**, singular or plural.
  Each `background` entry says which of them it uses. In every batch, each of the
  five also appears in at least one `other_matter` document. A document may use
  more of them than it has to. For example: filing
  of past order forms, an inventory of display items, reprinting price labels
  with unchanged prices, a survey of how a channel's staff are trained, a
  customer newsletter looking for photographs.
* A `background` entry with `scheme: true`, and now and then an `other_matter`
  document, takes the same form as a programme: a named, dated, temporary scheme
  with a start and an end, about something harmless (a recycling drive, a
  clean-desk fortnight, a badge renewal). The script cannot check this.
* The script prints document length by role. Keep the roles' lengths alike.

## What you hand in

In `drafts/`:

* one `.txt` file per document (any names);
* `manifest.jsonl`, one line per document:
  `{"file": "a.txt", "role": "evidence", "slot": "s01", "regions": ["North"], "time_window": {"start": "2018-05-01", "end": "2018-05-31"}}`
  (`slot` is `null` for `background` and `reference`). `evidence`, `other_time`
  and `other_region` lines also have `name`, the programme's name as the text
  writes it; the `evidence` of a real chain has that chain's name. No two
  programmes share a name, and no other document uses one. `chain`, `indirect`
  and `look_alike` lines have the further keys named above;
* `causes.json`: for each documented slot one sentence of 5 to 40 words that says
  what the reason is, with its programme name, no digits:
  `{"s01": "The temporary four-item minimum order under the <name> programme."}`

## Review

The check cannot read meaning. When a batch passes, reread, for each of its
slots, all documents whose labels match its region and month (including
company-wide and background ones) and all documents whose terms resolve to it,
and confirm:

1. a documented slot: exactly one reason applies, the one in `causes.json`, and
   it fits the measure and direction;
2. an unexplained slot: nothing there applied that could change what a sales
   record contains;
3. no `background` or `other_matter` document could do so anywhere;
4. each chain, read in date order, has one outcome, the one in `final` and
   `ending`, and only its last document settles it;
5. each `indirect` and `look_alike` document resolves to exactly the `region` and
   `month` in its `terms`, and no other document gives that away.

## After the review

Another session reads the finished documents. What it finds comes back as
`review_findings.jsonl` in this directory: one line each, with `id`, the draft
`file` (or `null`), `ref`, `problem`, `sure` and a `note`. If that file is there
and `--responses` says findings are open, answer them before anything else:

1. For each finding, fix the draft documents, keeping every rule of this brief;
   or, if you are sure the finding is wrong, dispute it.
2. Add one line per finding to `responses.jsonl`:
   `{"id": "F1a2b3c4d", "action": "fixed"}` or
   `{"id": "F1a2b3c4d", "action": "disputed", "reason": "..."}`.
   The reviewer reads the reason: say what the document says and why that is
   right. Do not name roles, file names or what a document was written to be.
3. Run `python3 check_corpus.py --drafts drafts --slots slot_data.json --responses`,
   then the final check again (see "At the end"). Documents keep their ids, so
   only what you changed is read again.

Do not edit `review_findings.jsonl`, `carried.json` or `ids.json`.

## At the end

When every batch is recorded, run
`python3 check_corpus.py --drafts drafts --slots slot_data.json --out out` (if
`out/` is there from a session that was cut off, delete it first). Fix drafts
until it passes. It names the files anew and draws the document ids; do not edit
anything in `out/`. Then report how many batches and documents you wrote and
what you changed in the reviews. Do not report document texts.
