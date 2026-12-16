# Working rules

For people and agents alike.

- **Changes:** one small, coherent change at a time, titled by what it does. Use pull requests for owner
  review unless the owner asks for a direct push.
- **Version:** raise [VERSION](VERSION) in its own commit. Changes to CLI options, the public API or result
  formats raise the minor number. Other changes raise the patch number.
- **Decisions:** [ADRs](docs/adr/README.md) bind and are immutable.
  [ADR-0001](docs/adr/0001-project-boundary.md) covers layout and how work is done.
- **Publication:** keep examples generic. No personal or machine details, private paths, access instructions,
  deployment settings, model data or run artifacts in files, issues, logs or commit metadata. Before pushing,
  check every outgoing revision, including authors and messages, with the private leak checker. Do not copy
  its rules into this repository.
- **Isolation:** keep one-off probes and measurements outside version control. Run builds in a disposable
  environment with read-only source mounts. Never change the host, install a candidate or edit a running engine.
  Hardware work needs exclusive access and the normal resource checks. Stop on failure. A skip is not a pass.
- **Regime suites:** keep shape generation independent of current models and dispatch frequency. Report
  untestable regimes. Separate numerical fixtures from both timing phases, and keep the holdout shapes
  out of candidate selection. Update the README when adding supported timing capabilities.
- **Trace evidence:** validate completed models with outside workload data. Trace frequencies and outcomes
  do not change the search. Keep generated models and traces private.
- **Engine changes:** follow [c0ven's rules](https://github.com/avra-m3/c0ven/blob/main/AGENTS.md) in a separate
  pull request there, with correctness evidence and measurement records. No Strata code.
- **Checks:** run the host tests and lint in the [README](README.md#documentation). For a change to compilation
  or a kernel description, also compare against an independent production build.

- **Adaptive search:** keep timing budget, confidence and coverage in the result. Do not promote a
  bracket to a dispatch threshold or treat logical traffic as a device counter.

## Writing docs

- A page in `docs/` is a reference for users or developers, and the one source of truth for its subject. The
  README's [Documentation](README.md#documentation) list names each page's subject. A new page needs a subject no
  page holds.
- Plans, hypotheses, status and designs for work not yet built go in
  [GitHub issues](https://github.com/avra-m3/c0ven-xmx-profiler/issues), not in `docs/`. Once the work is built,
  the pages it changes describe it, and each decision it made is an ADR.
- Write reference, not narrative. Say what is, in the present tense. Leave out how a page or a fact came to be:
  who wrote it, what was tried first, what a review found. A date belongs next to the value it qualifies, not in the
  story of the page.
- Plain words, short sentences. Simple English over technical shorthand where both say the same.
- No codenames. Name the thing, or link the record, ADR or issue that holds it: not "P27 measured", "H9" or
  "stage 5". Names a reader types or searches for stay: files, functions, kernels, tests, flags, prompts, ADR
  numbers, commits.
- Each measured number links to a public record with the revision, versions and method.
- An unmeasured number is labelled *estimate*, with its method.
- One home per fact; elsewhere, link to it. The engine defines its own layouts and build flags.

## Writing code comments

- A comment says what the code cannot: why it is this way, an invariant, a unit, a layout or a contract. One or two
  lines is usual, four at most. A file's header says what the file is for in at most five lines. A fact that does
  not fit goes next to the line it concerns, or in a doc the comment links.
- No measurements, timings, dates or the story of an experiment in a comment. If the reason rests on a measurement,
  give the reason in a short clause and the record's path.
- Do not restate the code, describe earlier versions, or use codenames.
- Public Python functions and classes document their contract in full:
  each field or argument, units, ownership and errors. Tersely.

## Avoid repetitive structure

In docs and comments alike, repeated shapes read as machine-made
([Signs of AI writing](https://en.wikipedia.org/wiki/Wikipedia:Signs_of_AI_writing)). Check drafts for:

- Lists for non-parallel items; prose suits connected points. Bold lead-ins only in reference lists, like this page's.
- Threes by habit. Give as many items as exist.
- Denying unmade claims: "not just X, but Y", "Y rather than X".
- "Serves as", "stands as", "features". Write "is".
- Trailing "-ing" commentary ("…, highlighting…"). A consequence that matters gets its own sentence and evidence.
- Synonyms for one thing.
- Recaps, "key takeaways", closing outlooks.
- Bold beyond definitions and warnings.
- Frequent em dashes.
- Title-case or skipped headings, horizontal rules, emoji.
- Sentences sharing one opening or rhythm.
