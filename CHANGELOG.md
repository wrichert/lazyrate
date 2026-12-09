# Changelog

## Unreleased

- Fix: on a NAS (SMB / NFS share) the background indexers crashed with "database is locked"; SQLite keeps
  the rollback journal there, so lazyrate's own connections now take turns

## 0.1.4

- Move photos to the Trash by rating: `D` in the UI (rejected by default), `lazyrate delete ROOT --rating 0` on the
  command line (`--query`, `--dry-run`, asks unless `--yes`); RAW twins and XMP sidecars go along, the database
  forgets them, the Trash can put them back
- Fix: the right pane's image left stray marks ("?" or accents) in the terminal's last column in Ghostty
- Grid: click a photo to select it, double-click to show it in full view
- README: screenshots of the browser map

## 0.1.3

- Fix: the browser map (`M`, `lazyrate map`) showed "Access blocked" tiles in Firefox; OpenStreetMap needs a
  Referer, which pages opened as files don't send. The page is now served on `http://127.0.0.1` (photos too)
- Fix: a background refresh finishing during shutdown could crash on the already removed status bar

## 0.1.2

- `camera:samsung galaxy s24` works without quotes: a camera or lens filter takes the following words as long as
  they continue a camera / lens name of the folder (before, only `samsung` was the filter and the rest an AI search)
- `lazyrate stats` lists the cameras and their most used lenses, with photo counts (names for `camera:` filters)
- `ctrl+f` / `ctrl+b` (and `ctrl+d` / `ctrl+u`) page down / up like `pgdn` / `pgup`
- Drag the line left of the right pane to resize it; the info pane and the preview / map pane each keep their width

## 0.1.1

Scripts and LLM agents
- `lazyrate guide`: a compact manual for agents (workflow, JSON fields, safety rules)
- `index`: compute duplicates, sharpness, metadata and AI data without the TUI
- `set --rating N PATH...` (or stdin): rate like the keys do; RAW twins follow, XMP written if on
- `list --unrated`, `--query` (same forms as search) and `--json`
- `duplicates [--json] [--keep-best]`, `suggestions [--json]`, `accept`: groups, AI suggestions and acting on them;
  every change command has `--dry-run`
- `sheet`: numbered contact sheet of photos for vision models (RAW, HEIC, rotation handled)

Other
- README animation of the main features (public-domain demo photos; scripts to rebuild it in `scripts/`)
- Fix: a background reader finishing during shutdown could crash on the already removed sidebar

## 0.1.0 — first release

Rating
- Terminal UI to rate thousands of photos with single keys: `0`/`x` reject, `1`–`5` stars, undo, auto-advance
- Single view, full view, thumbnail grid with sections (folder, date, place, rating), 100 % view to check focus
- Real images in kitty-graphics terminals (Ghostty, kitty, WezTerm), Sixel or block characters elsewhere; prefetched
  and encoded in the background so flipping through stays fast
- Rating pace and time left for the unrated photos

Formats and files
- JPEG, PNG, HEIC, WebP, TIFF and RAW (NEF, CR2, CR3, ARW, RAF, ORF, RW2, DNG, …) through the embedded preview;
  RAW+JPEG pairs count as one photo
- Ratings in `.lazyrate.sqlite` next to the photos; optionally also as XMP (sidecars or inside JPEGs) for Lightroom,
  darktable, digiKam, Capture One; ratings found in files are taken over
- Photos moved or renamed inside the folder keep their rating; `lazyrate prune` forgets photos that are gone

Finding photos
- Near-duplicate groups (bursts, resized copies) with the sharpest shot marked `best?`
- Places from GPS (offline), map pane and browser map, search by place, coordinates, camera, lens and date

AI (optional, `lazyrate[ml]`, all local)
- CLIP image descriptions; text search ("dog in snow")
- Receipts, screenshots and documents suggested for rejection from the first photo on
- Reject and star models learned from your own ratings, with cross-validated accuracy

Command line
- `rate`, `stats`, `export` (copy or symlink), `list` (paths by rating, e.g. for `xargs -0 trash`), `classify`,
  `search`, `map`, `prune`
