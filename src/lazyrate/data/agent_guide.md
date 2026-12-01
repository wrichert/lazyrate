# lazyrate for scripts and LLM agents

lazyrate rates photos (rejected or 1–5 stars) in a folder tree. Ratings live in `ROOT/.lazyrate.sqlite`, keyed by
the path relative to ROOT. People rate in the terminal UI (`lazyrate ROOT`); scripts and agents use the commands
below. They print results to stdout and progress / summaries to stderr. With `--json` stdout has one JSON object per
line. Exit code 0 = done, 2 = usage error (message on stderr, nothing changed).

## Ratings

| Value | Meaning |
|---|---|
| `null` | unrated |
| `0` | rejected |
| `1`–`5` | stars |

RAW+JPEG pairs (`DSC_1.JPG` + `DSC_1.NEF`, same folder) are one photo: rating either file rates both. `list`
prints both files (so deleting or exporting takes both); in its JSON the RAW file has `raw_of` set to its JPEG, so
skip those when looking at photos. If the user switched
on XMP ratings in the UI, every rating is also written as XMP (sidecar or inside the JPEG); this happens
automatically.

## Workflow

```sh
lazyrate index ROOT                          # once: duplicates, camera/date/GPS, AI data (if lazyrate[ml])
lazyrate list ROOT --unrated --json          # what is left
lazyrate duplicates ROOT --json              # bursts and copies, with the suggested best of each
lazyrate duplicates ROOT --keep-best --dry-run   # then without --dry-run
lazyrate suggestions ROOT --json             # AI: suggested rating per unrated photo (needs lazyrate[ml])
lazyrate accept ROOT --kind reject --min-confidence 0.95 --dry-run   # then without --dry-run
lazyrate sheet --root ROOT -o sheet.jpg < paths.txt  # look at photos (see below)
lazyrate set --root ROOT --rating 4 a.jpg b.jpg       # your own decisions
lazyrate export ROOT DEST --min-rating 4     # copy the keepers
lazyrate delete ROOT --rating 0 --dry-run    # rejects to the Trash: check, ask the user, then --yes
```

Always run changing commands with `--dry-run` first and show the user what would change.

## Commands

**`lazyrate index [ROOT] [--no-ai]`** computes what the other commands need; later runs only process new or changed
files. The other commands index what they need themselves, so this is optional but makes them fast.

**`lazyrate list [ROOT] (--rating N ... | --min-rating N | --unrated) [--query Q] [--json | -0]`**
Paths relative to ROOT, sorted; only photos that exist. `--query` takes the same forms as `lazyrate search`:
a place (`madeira`), coordinates (`@32.75,-16.95 50km`), filters (`camera:nikon`, `camera:phone`, `lens:24-70`,
`2024`, `2024-08`, `2023..2024`) or, with AI, a description (`beach sunset`); combinable (`madeira camera:nikon 2024`).
JSON fields: `path`, `rating`, `captured_at` (EXIF time, no time zone), `camera`, `lens`,
`place` (`town`, `region`, `country`), `latitude`, `longitude`, `raw_of` (the JPEG of a RAW+JPEG pair, else null).

**`lazyrate set --root ROOT (--rating N | --unrate) [PATH ...] [-0] [--dry-run] [--json]`**
Paths relative to ROOT or absolute inside it; without PATH arguments they are read from stdin, one per line
(`-0`: NUL-separated). All paths are checked first; if one is unknown nothing changes.
JSON per change: `path`, `previous_rating`, `rating`.

**`lazyrate duplicates [ROOT] [--json] [--keep-best [--dry-run]]`**
Groups of near-identical photos (bursts, resized copies) taken within 15 minutes. JSON per group: `best` (path or
null) and `members` (`path`, `rating`, `sharpness`). `best` is the sharpest of the members the AI rates highest
(without AI: the sharpest). Sharpness compares shots of the same scene only; do not compare it across groups.
`--keep-best` rejects the other members that are unrated; rated photos are never changed.

**`lazyrate suggestions [ROOT] [--kind reject|stars|all] [--min-confidence X] [--json]`** (needs `lazyrate[ml]`)
Unrated photos only, surest first. JSON: `path`, `suggested_rating` (0–5, or null = "keep, stars unknown"),
`confidence`, `reason` (`document` for receipts, screenshots, signs; else null), `reject_probability`,
`expected_stars`. Receipts and documents are suggested from the start; everything else once the user has rated at
least 10 rejected and 10 starred photos (stars: 30 starred). The models learn the user's own taste; ask before
accepting star suggestions in bulk.

**`lazyrate accept [ROOT] [--kind reject|stars|all] [--min-confidence X] [--dry-run] [--json]`** (needs
`lazyrate[ml]`) rates unrated photos as suggested. Defaults: `--kind reject`, `--min-confidence 0.9`.

**`lazyrate delete [ROOT] (--rating N ... | --min-rating N) [--query Q] [--dry-run] [--yes]`** moves the selected
photos to the Trash (never deletes for good), with their RAW twins and XMP sidecars, and forgets them in the database.
Prints the photo paths it moves (or would move). Without a terminal it needs `--yes`; always run `--dry-run` first,
show the list and ask the user.

Also: `lazyrate stats ROOT` (counts and AI accuracy), `lazyrate search ROOT QUERY`, `lazyrate export ROOT DEST`,
`lazyrate prune ROOT` (forget photos no longer on disk), `lazyrate COMMAND --help`.

## Looking at photos

**`lazyrate sheet --root ROOT -o sheet.jpg [PATH ...] [--columns 5] [--tile-px 384] [--json]`** draws the photos
(arguments, else stdin) on one numbered contact sheet and prints `number<TAB>path` (`--json`: `number`, `path`).
One sheet of 20 photos costs a model far fewer tokens than 20 images. RAW, HEIC and rotated photos are handled.

```sh
lazyrate list ROOT --unrated --json | jq -r 'select(.raw_of == null) | .path' | head -20 \
  | lazyrate sheet --root ROOT -o /tmp/sheet.jpg
```

Look at the sheet, decide, then rate by path with `lazyrate set`. For detail (focus, eyes), use larger tiles and fewer
photos (`--tile-px 1024 --columns 2`). Metadata beyond the JSON fields: `exiftool -json FILE`.

## Notes

- Paths are relative to ROOT; run commands on the same ROOT the user rates in the UI (a sub folder has its own
  database).
- If the terminal UI is open on the same folder, it shows changes made by commands only after a rescan (`r`).
- lazyrate deletes nothing for good: `lazyrate delete` moves files to the Trash, and only after the user agreed.
  Other commands never move or delete files.
