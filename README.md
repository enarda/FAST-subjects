# FAST Subject Assistant

Suggests FAST Topical subject headings for an item: a thesis, a report, a dataset, anything with a title and a description. It reads the item's title, keywords and abstract, proposes headings from OCLC's FAST vocabulary, and gives each suggestion a one-sentence reason and a ready-to-paste MARC line. A cataloger decides which to keep.

It was built for DRUM, the University of Maryland's digital repository, and reads DRUM records directly; any item can be typed or pasted in. Everything runs on your own computer, including the AI models.

**Status.** A research prototype, version 0.8.0. The search, the AI judging and both review pages are built, tested, and have run on real DRUM collections with all three models. No one has yet measured how accurate the suggestions are; that needs catalogers' judgment, and the method is still being decided (see `ROADMAP.md`).

## What it does

For each item, three steps run in order:

1. **Find candidates.** The item is compared with every current FAST Topical heading (440,612, including alternate forms), in two ways. *Word search* finds headings that share distinctive words with the item. *Meaning search*, when installed, finds headings worded differently from the item but close in meaning (for a paper on baseball strikes, `Collective bargaining--Baseball`). The two lists are merged; a heading both searches found ranks higher.
2. **Rank.** Headings catalogers use often, by WorldCat usage counts, get a modest boost. No more than three headings that share a main heading (`Excavations (Archaeology)--...`) stay, and the plain main heading keeps its place. The top 30 go on.
3. **Judge.** A small AI model, running on your computer, reads the item and the 30 candidates and keeps only the headings that name what the item is about, with a sentence for each. Word search catches look-alikes that mean something else (a survey of the "College Creek" area pulls in `Creek Indians`); this step exists to remove them. In a thorough search, three models judge and a heading is suggested when at least two keep it.

Nothing here changes DRUM. The tool reads DRUM's public records, the same ones anyone can view, and never writes back.

## Safeguards

- **The AI runs locally.** Item text stays on your computer. The one exception is a remote model, which has to be set up and chosen by name (`docs/ARCHITECTURE.md`); a run that uses it says where the text is going.
- **Suggestions come only from the candidate list.** The model can only choose among the 30 candidates, and its answer is checked word for word. If any part of an answer fails the check, the whole answer is discarded and that model suggests nothing for the item. A blank is the intended failure.
- **A blank says why.** The model judged that nothing fit; its answer failed the check; no answer came back; or there were no candidates. Only the first is a judgment, and the pages keep them apart.
- **Retired headings stay out.** The 46,153 headings FAST marks as deleted are never suggested.
- **Thin evidence is labeled.** Each item shows what its search used: its abstract, its description, text you entered, or (when it has none of these) its title and keywords only.

## Installing

Everything runs from a terminal (Terminal on a Mac, PowerShell on Windows). Each command asks for what it needs and suggests an answer; press Enter to accept.

1. **Python** 3.10 or newer, from [python.org](https://www.python.org/downloads/).
2. **llama.cpp**, which runs the AI models:
   - Mac: `brew install llama.cpp`
   - Windows: `winget install llama.cpp`

   Open a new terminal afterwards so it can find the program.
3. **This tool.** In a terminal, go to this folder (type `cd `, drag the folder onto the window, press Enter), then:
   ```
   pip install ".[dense]"
   ```
   This includes meaning search, which is recommended and a larger download. `pip install .` installs without it.
4. **The FAST vocabulary**, once:
   ```
   fastsub setup
   ```
   It asks permission to download the FAST Topical file from OCLC, converts it and builds the search index (a few minutes), then builds the meaning-search index (about a minute with a graphics card, around ten without).

To upgrade, replace the folder's files, run the `pip install` line again, and check `fastsub --version`. If a message says the search index was built with older settings, run `fastsub setup --rebuild`.

## For one item

```
fastsub start
```

Your browser opens the FAST Subject Assistant. Leave the terminal open while you use it; Ctrl+C there stops it. The page runs only on your computer.

1. **Describe the item.** Fill in any of **Title**, **Abstract or description** (paste the abstract, or describe the work in your own words) and **Author's keywords** (separated by semicolons). One field is enough. To start from a DRUM item, paste its link into **Start from a DRUM item** and press **Fill in**; you can edit the fields before searching.
2. **Choose Quick or Thorough.** Quick asks one model. Thorough asks all three in turn and suggests a heading when two keep it; it takes longer, because each model has to start. The model used last stays running, so the next Quick search starts at once.
3. **Read the suggestions.** Each heading comes with the model's reason, a link to its FAST record, and in Thorough, how many models kept it. Untick any you don't want; the MARC lines below follow your ticks and copy with one button. Headings only one model kept are under **Set aside**, and the candidates no model kept are listed too, so you can add one.

Every item you search is kept, and recent ones are listed under the form. **Edit and rerun** brings an item back into the form.

## For a collection

On the same page, the **Whole collection** tab takes a DRUM collection link: press **Find**, choose the models, press **Run collection**. The review page opens when the run finishes. From a terminal, the same run is:

```
fastsub compare
```

It asks for the collection (paste its address from DRUM; a `hdl.handle.net/1903/...` link works too), which models to run, and whether to open the results. The first run downloads each model (13 GB for all three); later runs start in seconds. Running a collection again reuses the items already downloaded, after asking.

Each run leaves a results folder:

- **`review.html`**, the one to start with. It opens in any browser, offline. The left column lists the items, with filters for **Models differ**, **Problems** and **Nothing fit**. Selecting an item shows its text and keywords, every candidate with the models that kept it, its broader term, and each model's reason. *Meaning match* marks a heading only meaning search found; *words + meaning*, one both found. Each item has a MARC box that turns the headings you choose (suggested, any model, all models, or one model) into lines such as `650 #7 $a Excavations (Archaeology) $2 fast $0 (OCoLC)fst…`. `j` and `k` move between items. The page records nothing you decide.
- **`summary.md`**: per model, how often it gave a usable answer, how many headings it kept and how fast it was, and how often the models agreed.
- **`disagreements.csv`**: the items where models chose differently, side by side, with links to DRUM. Opens in Excel or Google Sheets.

`fastsub report` shows the latest run's summary again and rebuilds its files.

## If something goes wrong

| Message | What to do |
|---|---|
| `fastsub: command not found` (or "not recognized") | Use `python -m fastsub` in place of `fastsub` |
| `pip: command not found` | Use `python -m pip install ".[dense]"` (on Windows, `py -m pip ...`) |
| "The AI model runs through llama.cpp, which isn't installed" | Install llama.cpp, then open a new terminal |
| A model "stopped before it was ready" and mentions memory | It doesn't fit on the graphics card. The tool skips it and prints a command that runs it with part of the work on the main processor (slower) |
| "review.html could not be written" | The message ends with the reason. `python -m fastsub.review_page "<results folder>"` shows the full details. Check `fastsub --version` matches this folder; if not, run the `pip install` line again |
| "Couldn't reach DRUM" | Check the internet connection |
| The download from OCLC fails | Setup gives the OCLC page to download the file in a browser, then asks where you saved it |
| "The search index ... was built with older settings" | `fastsub setup --rebuild` |

## Where the files go

Everything the tool makes is in one folder, **FAST Subject Assistant**, in your home folder (or wherever `FASTSUB_HOME` points):

| Folder | Holds |
|---|---|
| `vocabulary` | The FAST file, the search indexes, and `SOURCE.json` recording which FAST release they came from |
| `collections` | Item records downloaded from DRUM |
| `runs` | One folder per item or collection run. Besides the results, `RUN.json` records the models and settings, and each model's log records every question and answer, so any suggestion can be traced to its inputs |

llama.cpp keeps the models in its own folder. Allow about 14 GB of disk, mostly for the three models.

## The models

Three small models that fit an 8 GB graphics card, compared side by side to find the best balance of small and capable: Ministral 3 8B (about 5 GB, the baseline), Qwen3.5 4B (about 3 GB) and Gemma 4 E4B (about 5 GB). One is loaded at a time.

## Words used here

| Term | Meaning |
|---|---|
| **FAST** | Faceted Application of Subject Terminology, OCLC's subject vocabulary derived from LCSH. This tool uses the Topical facet |
| **DRUM** | Digital Repository at the University of Maryland |
| **Heading** | One FAST subject term. Some are subdivided: `Excavations (Archaeology)--Maryland` |
| **Candidate** | A heading the search proposes for the models to judge |
| **Usage count** | How many WorldCat records use a heading, from the FAST file |
| **Word search (TF-IDF)** | Scores how much distinctive wording two texts share. It has no grasp of meaning, which is why "College Creek" can match "Creek Indians" |
| **Meaning search** | A small language model that places texts with similar meanings near each other |
| **Run log** | For every item: what the model was asked, what it answered, and how the answer was checked |

## For developers

`docs/ARCHITECTURE.md` maps the code and says where new parts go; `docs/DECISIONS.md` gives the reasoning and evidence behind each rule and value; `CHANGELOG.md` and `ROADMAP.md` cover what changed and what comes next.

```
pip install -e ".[test]"
python -m pytest
```

## Credits and license

FAST data: OCLC, released under the [Open Data Commons Attribution License (ODC-By)](https://opendatacommons.org/licenses/by/1-0/). FAST is not distributed with this tool; `fastsub setup` downloads it from OCLC. Any work that uses FAST data must credit OCLC.

Word search and index storage were adapted from the LCGFT Cataloging Assistant, an earlier project by the same author (MIT).

This tool is released under the MIT License; see `LICENSE`.
