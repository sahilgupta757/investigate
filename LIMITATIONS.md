# Limitations

## This is not investment advice

InvestiGate is a personal showcase and learning project. It is not a financial product or an
advisory service, and it is not registered with SEBI as an investment adviser or research
analyst.

- The public demo is built never to give a buy, sell or hold call, a rating or a price
  target. Code blocks a report that contains a known recommendation phrase before it is shown,
  but a list of phrases cannot catch every wording.
- A report describes public data about one stock. It does not know your situation, and it can
  be wrong.

## The data may be old or incomplete

- Data comes from public sources (Yahoo Finance, Screener.in and Google News) that can be
  late, wrong or unavailable.
- When a live source fails, the five sample stocks fall back to a saved copy, and company
  financials fall back to a weekly copy. Every report says which data was live, which was a
  copy, and the date of that copy.
- A missing value stays missing. The agent does not estimate it.

## News is third-party text

Headlines and publisher names come from other websites. The app passes them to the model as
data, caps their length and checks that every link in a report came from a news result. It
cannot check whether a headline is true.

## The model can still be wrong

Code checks that every number in a report appears in the tool data. It does not check that a
number is attached to the right field, or that the reasoning around it is sound. The second
model call that argues against each report helps, but it is not a guarantee.

## Limits may refuse a run

To keep a free public demo running, each visitor gets 5 runs per day and the whole site 50,
with at most 2 at a time. The free model tier also has daily quotas that reset at midnight
Pacific time (1:30 pm IST in winter). When a limit is reached, the page says so instead of running.

## Use at your own risk

You are responsible for any investment decision you make. The author accepts no liability
for losses arising from the use of this software.
