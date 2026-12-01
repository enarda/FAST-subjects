# FAST Subject Assistant

A research prototype that suggests FAST Topical subject headings for items in DRUM, the University of Maryland's digital repository. It reads an item's title, keywords and abstract, proposes headings from the FAST vocabulary, and gives each suggestion a one-sentence reason. A cataloger reviews the suggestions and decides which to keep.

**Current state (30 September 2026, version 0.3.0):** the search and filtering steps are built and tested, and each comparison now produces a web page (`review.html`) for reading the results item by item. Earlier in the day the AI filtering step had been tested against a stand-in server only; it has since run on a real collection with one real model (Qwen3.5 4B, 14 items), and the three-model comparison on the full pilot collection remains to be done. The review spreadsheet that records catalogers' decisions is planned and has not been built. No one has measured how accurate the suggestions are. Treat everything below as a description of a work in progress.

> **New in 0.7.0: one item at a time.** `fastsub start` opens a page in your browser where you describe a single item (title, abstract or your own description, the author's keywords) and get suggested headings with reasons and MARC lines. This is now the main way in; running a whole collection stays available. See [For one item](#for-one-item) below.

> **Repository note.** The retrieval revisions of 1 October 2026 (version 0.4.0: stop words in the index, a gentler usage rerank, a per-base-label cap) are in the code and unit-tested; see `docs/phase4-retrieval-revisions.md`. The index must be rebuilt (`fastsub setup --rebuild`) before they take effect, and the before/after verification on the real index is still pending. This README describes the 0.3.0 behavior unless it says otherwise.

## What it does

For each item, four steps run in order:

1. **Match.** The item's title, keywords and abstract are compared with every current FAST Topical heading (440,612 of them, including alternate forms such as "Also known as" terms), in two ways. *Word search* finds headings that share words with the item; its 100 closest matches move on. *Meaning search*, when installed, uses a small language model that places texts with similar meanings near each other, so it also finds headings worded differently from the item (for a paper on baseball strikes, `Collective bargaining--Baseball`); its 50 closest move on. The two lists are merged, and a heading both searches found ranks higher. Each item takes well under a second.
2. **Rank.** Headings that catalogers use often, according to WorldCat usage counts, receive a modest boost. The top 30 remain.
3. **Filter.** A small AI language model, running on your own computer, reads the item and the 30 candidates and keeps only the headings that describe its subject matter. It writes one sentence for each heading it keeps. Step 1 casts a wide net, and it catches look-alike words that mean something else: in the pilot collection, a survey of the "College Creek" area pulled in the "Creek Indians" headings. Step 3 exists to remove those.
4. **Review** *(planned).* The surviving headings go into a spreadsheet, one row per suggestion, with an empty `decision` column for the cataloger. Returned decisions will accumulate into a record of what catalogers accept.

Nothing in this tool changes DRUM. It downloads item records through DRUM's public interface, the same records anyone can view, and never writes back.

## Safeguards built in

- **The AI step runs locally.** Item text stays on your machine. A cloud option is reserved in the settings and switched off.
- **Suggestions come only from the candidate list.** The model's answer is checked against the 30 candidates word for word. If any heading in the answer differs from a candidate, the whole answer is discarded and the item receives no suggestions. A blank result is the intended failure.
- **A blank means one of four things, and the log keeps them apart.** The model judged that nothing fit; its answer failed the check; the model server did not respond; or there were no candidates. Only the first is a judgment.
- **Retired headings stay out.** 46,153 headings in the FAST file are marked deleted. They stay in the data so an old heading found on an item can be redirected to its replacement, and they never appear as suggestions.
- **Items without an abstract still get candidates.** Their search uses the description of the collection they belong to, and the review spreadsheet will label these rows `collection_description` so a reviewer knows the suggestion rests on thinner evidence. In the 99-item pilot, 87 items used their own abstract, 1 used its own description, and 11 used the collection's.

## Where things stand

| Piece | State |
|---|---|
| Reading the FAST vocabulary file (486,765 records) | Working. Tested on the full file; takes about a minute |
| Building the search index | Working. Tested on the full vocabulary; about 11 seconds to build, 331 MB on disk |
| Downloading a collection's items from DRUM | Built. Checked against DRUM's live interface for the record layout; the download itself has been tested with a stand-in |
| Match and rank (steps 1–2) | Working. Run on all 99 pilot items. Results are mixed. See the sample below |
| AI filter (step 3) | Built. Tested with a stand-in server, and run once on a 14-item collection with one real model (Qwen3.5 4B). No accuracy measurement yet |
| Comparing three candidate models | Built as one command that downloads the collection, runs each model and writes the report. Tested end to end with a stand-in model server, and run with one real model on a small collection. **The three-model comparison on the pilot collection has not been run** |
| Review page (`review.html`) | Built in 0.3.0. One self-contained page per comparison: every item with each model's headings and reasons, a filter for items where the models differ, and a generator for MARC 650 lines. Checked in a browser; it records no decisions |
| Review spreadsheet (step 4) | Not built |
| Accuracy evaluation | Not built. Planned as acceptance testing by catalogers |

**A sample of step 1–2 output.** `data/phase4_preview.csv` holds the 30 candidates for each of the 99 items in the *Archaeology in Annapolis* pilot collection, before any AI filtering (2,970 rows). At its best, *Archaeological Excavations at 18AP14* is offered "Excavations (Archaeology)" at the top. At its worst, many candidates are unrelated. This is the reason for step 3. The columns `rationale` and `decision` are empty because those belong to the later steps.

## Which AI model?

The tool is designed for ordinary hardware, including computers with a graphics card that has 8 GB of memory. Three models are set up for a side-by-side trial to find the best balance of small and capable:

| Model | Download size | Role |
|---|---|---|
| Ministral 3 8B | about 5 GB | The baseline |
| Qwen3.5 4B | about 3 GB | Candidate default |
| Gemma 4 E4B | about 5 GB | Candidate default |

All three are downloaded automatically on first use, in compressed ("4-bit quantized") versions that fit an 8 GB card. The tool loads one at a time.

The trial runs each model over the same items and produces a table showing how often each gives a usable answer, how many headings it keeps on average, how fast it is, and how often the models agree. The disagreements are exported as a list for a person to check by hand. This measures behavior. Accuracy needs a cataloger's judgment.

## Trying it

Everything runs from a few short commands typed into a terminal (Terminal on a Mac, PowerShell on Windows). Each command asks for what it needs and suggests an answer; press Enter to accept the suggestion.

### Once per computer

1. **Install Python** (version 3.10 or newer) from [python.org](https://www.python.org/downloads/), if it isn't already installed.
2. **Install llama.cpp**, the program that runs the AI models locally. In a terminal:
   - Mac: `brew install llama.cpp`
   - Windows: `winget install llama.cpp`

   Close the terminal and open a new one afterwards, so it can find the new program.
3. **Install this tool.** In a terminal, go to this folder (type `cd `, drag the folder onto the terminal window, and press Enter), then type:
   ```
   pip install .
   ```
   The full stop at the end is part of the command: it means "this folder".

   To add meaning search (recommended), install it with this instead. It is a larger download:
   ```
   pip install ".[dense]"
   ```
4. **Set up the FAST vocabulary.**
   ```
   fastsub setup
   ```
   It asks permission to download the FAST Topical file from OCLC, converts it, and builds the search index. This takes a few minutes and is needed once. With meaning search installed, it then offers to build the meaning-search index: about a minute with a graphics card, around ten without. Installed meaning search later? Run `fastsub setup` again and it builds just that part.

### Upgrading from an earlier copy

Replace the files in this folder, then run `pip install .` again and check `fastsub --version`. Anyone editing the code can run `pip install -e .` once instead; the command then follows the folder. Your workspace (vocabulary, downloaded collections, earlier runs) stays as it is, and `fastsub report` builds `review.html` for runs made before 0.3.0.

### For one item

5. **Open the page.**
   ```
   fastsub start
   ```
   Your browser opens the FAST Subject Assistant. Leave the terminal window open while you use it; press Ctrl+C there to stop. The page runs only on your computer.
6. **Describe the item.** Fill in any of the three fields: **Title**, **Abstract or description** (paste the abstract, or describe the work in your own words), and **Author's keywords** (separated by semicolons). One field is enough. To start from an item already in DRUM, paste its link into **Start from a DRUM item** and press **Fill in**; you can edit the fields before searching.
7. **Choose how careful.** **Quick** asks one model (pick which). **Thorough** asks all three in turn and suggests a heading only when two of the three keep it; it takes longer, because each model has to start. The model used last stays running, so the next Quick search starts at once.
8. **Read the suggestions.** Each suggested heading comes with the model's reason, a link to its FAST record, and (in Thorough) how many models kept it. Untick any you don't want; the MARC lines at the bottom follow your ticks and copy with one button. Headings only one model kept are under **Set aside**, and the candidates no model kept are listed too, so you can add one. When nothing is suggested, the page says why: the models judged that nothing fit, or no usable answer came back, or the search found no candidates.

Every item you search is kept (see *Where the files go*), and the most recent ones are listed under the form so you can reopen them. **Edit and rerun** brings an item back into the form. Switching to **Whole collection** and back returns you to where you were, with anything typed but not yet searched still in the form; **Clear** and **Describe another item** start a blank one.

### For each collection

The **Whole collection** tab on the same page runs a collection: paste the collection's address from DRUM, press **Find**, choose the models and press **Run collection**. The page shows progress and opens the review page (described in step 6 below) when the run finishes. Earlier runs are listed there too. The same run can be started from a terminal:

5. **Run the comparison.**
   ```
   fastsub compare
   ```
   It asks for three things:
   - **The collection.** Open the collection in DRUM, copy the address from the browser, and paste it. A handle link (`hdl.handle.net/1903/...`) also works. The tool downloads the collection's item records itself, then confirms the collection name with you.
   - **Which models.** Press Enter for all three, or type numbers such as `2` or `1,3`.
   - **Whether to open the results page** in your browser when it finishes.

   Each model starts, judges every item, and shuts down before the next one starts, with a running count on screen. **The first run downloads each model** (13 GB for all three), which can take a while on a slow connection. Later runs start in seconds.
6. **Read the results.** The results folder holds three files:
   - `review.html`: the one to start with. It opens in any web browser (the tool offers to open it when the run ends) and needs no internet connection. The left column lists the items, with filters for **Models differ**, **Problems** (a model gave no usable answer) and **Nothing fit**. Selecting an item shows its abstract and existing keywords, then every candidate heading with the models that kept it, the broader terms, and each model's one-sentence reason. A heading tagged *meaning match* came from meaning search alone; *words + meaning* means both searches found it. "Show unselected" lists the candidates nobody kept. Each item has a **MARC 650** box that turns the headings you choose (any model, all models, or one model) into `650 _7 $a … $2 fast $0 (OCoLC)fst…` lines ready to paste. The Summary tab repeats `summary.md`. `j` and `k` move between items. The page shows the models' suggestions and records nothing you decide.
   - `summary.md`: a table per model (how often it gave a usable answer, how many headings it kept, how fast it was) and how often the models agreed, with a key to the columns. It opens in any text editor.
   - `disagreements.csv`: one row per item where the models chose differently, with the item title, a link to it in DRUM, and each model's choices side by side. It opens in Excel or Google Sheets.

To see the latest results again later: `fastsub report` reprints the summary of the newest run, refreshes `summary.md` and `disagreements.csv`, and builds `review.html` if the run lacks one.

Running the same collection again reuses the item records already downloaded; the tool asks before using them, and answering `n` downloads a fresh copy.

### If something goes wrong

| Message | What to do |
|---|---|
| `fastsub: command not found` (or "not recognized") | Use `python -m fastsub` in place of `fastsub`, for example `python -m fastsub compare` |
| "The AI model runs through llama.cpp, which isn't installed" | Repeat step 2, then open a new terminal |
| `pip: command not found` | Use `python -m pip install .` (on Windows, `py -m pip install .`) |
| `review.html` isn't in the results folder, or the tool prints "review.html could not be written" | The installed copy of the tool is older than the source folder. `pip install .` copies the code at that moment, so changes to the folder do not reach the `fastsub` command until you run `pip install .` again (add `--force-reinstall` if pip says it is already satisfied). `fastsub --version` should print 0.3.0. If it does and the message still appears, it ends with the reason and a command that shows the full details: `python -m fastsub.report_html "<results folder>"` |
| A model "stopped before it was ready" and the message mentions memory | That model doesn't fit on the graphics card. The tool skips it and continues with the others, then prints a command that runs it again with part of the work moved to the main processor (slower, but it fits) |
| "Couldn't reach DRUM" | Check the internet connection. DRUM's public interface must be reachable from this computer |
| The download from OCLC fails | Setup gives the OCLC page to download the file from in a browser, then asks where you saved it |
| "The search index … was built with older settings" | The tool changed how it reads headings, and the saved index must be rebuilt once: `fastsub setup --rebuild --fast-file "<folder>\FASTTopical.marcxml.zip"`, using the file setup downloaded (it is in the **vocabulary** folder unless you supplied one) |

### Where the files go

Everything the tool creates lives in one folder, **FAST Subject Assistant**, in your home folder:

| Folder | Contents |
|---|---|
| `vocabulary` | The FAST file, the search index, and `SOURCE.json` recording which FAST release it came from and when |
| `collections` | The item records downloaded from DRUM, one folder per collection |
| `runs` | One folder per comparison or single item, named by date and collection (or item title). Besides the three result files, each holds `RUN.json` (which collection, models and settings were used) and, per model, a log of every question and answer, so any result can be traced to its inputs |

The AI models themselves are stored by llama.cpp in its own download folder.

**Disk space:** allow about 14 GB, mostly for the three models. The search index is 331 MB.

## Words used here

| Term | Meaning |
|---|---|
| **FAST** | Faceted Application of Subject Terminology, OCLC's simplified subject vocabulary derived from LCSH. This tool uses the Topical facet only |
| **DRUM** | Digital Repository at the University of Maryland |
| **Heading / label** | One FAST subject term. Some are subdivided (`Excavations (Archaeology)--Maryland`) |
| **Candidate** | A heading proposed by the search steps and passed to the AI filter |
| **Usage count** | How many times WorldCat records use a heading, stored in the FAST file |
| **TF-IDF** | The word-matching method behind steps 1–2. It scores how closely two pieces of text share distinctive words, and it has no grasp of meaning. That gap is why "College Creek" can match "Creek Indians" |
| **Language model / AI filter** | The program that reads an item and its candidates and decides which fit. Here it is a small model that runs on your own computer |
| **Local model server** | The background program that keeps the model loaded and answers requests. The tool starts and stops `llama-server` (part of llama.cpp) itself |
| **Run log** | A file recording, for every item, what the model was asked, what it answered, and how the answer was checked |
| **Item records** | The title, keywords, abstract and other descriptive fields of each item, downloaded from DRUM's public interface |

## Open questions

- Which model becomes the default. This waits for the comparison run.
- How random the models should be. The project rule is fully repeatable answers (temperature 0, meaning the same input always produces the same output). Two of the three models publish different recommended settings, so the trial should include runs at 0.
- How to measure success. Options include per-suggestion acceptance and coverage of the whole set. They produce different numbers, so the choice comes before any results are reported. Existing DRUM keywords in the pilot collection are local terms outside FAST and LCSH, so they cannot stand in as the correct answers.
- Whether to extend beyond the Topical facet. Form/Genre, names, places and dates are out of scope for this version.

## Credits and licence

FAST data comes from OCLC (2024-10-09 release) under the Open Data Commons Attribution License (ODC-By). Any writeup that uses it must credit OCLC. The search functions were adapted from the LCGFT Cataloging Assistant, an earlier project by the same author, released under the MIT licence.

Developers: see `docs/DEVELOPER-NOTES.md` for the module map, tests, open technical decisions, and provenance of each file.
