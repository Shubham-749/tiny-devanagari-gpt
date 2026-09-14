"""One-time data staging step, meant to run inside a Kaggle notebook: download
a language's processed corpus + tokenizer from Google Drive, reassemble any
split files, regenerate the combined/ splits, and tokenize into the binary
format hindi|nepali/train/train.py reads.

This is infrastructure glue (which files live where, not model-specific), so
it lives in scripts/ per the repo's "shared utilities, non-model-specific"
convention, and takes --lang to drive it for either language.

Meant to be run ONCE per language, with its output
(<lang>/data/processed/bin/) then saved as a Kaggle Dataset via "Save Version"
-> Output, so later GPU training notebooks can just attach that dataset
instead of re-running this (and re-spending internet/CPU time) every session.

Usage (inside a Kaggle notebook, needs `pip install gdown` first):
    python scripts/kaggle_prepare_data.py --lang hindi \
        --drive-folders 1bDix80cX3DjO8yYFQtrT3zvGHo7_Cv2N

    python scripts/kaggle_prepare_data.py --lang nepali \
        --drive-folders 1tGY-ImQd2c98hRBu883tn1kPsdSlGxQf \
                         1uqY_1kgjf5_AFP9wc5_2hsd52MKkmDMZ \
                         1bvD4SqPUZB_32KqFAniQ3Pgsh7xRdxOP

(Nepali's raw-scrape folder, 1W2RqN42Md7ZTwHwGr8bqWchuBV01VXxd, is
intentionally NOT passed here -- Phase 2 only needs the processed/combined
text and the tokenizer, not the original raw scrape.)

Because this reaches into the actual Drive folder structure, which wasn't
inspectable while writing this offline, treat the first real run on Kaggle as
a debugging pass -- print statements below are deliberately verbose so any
path-naming mismatch is easy to spot and patch.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys

LANG_CONFIG = {
    "hindi": {
        "tokenizer_model": "hindi/tokenizer/hindi_bpe.model",
        "combined_dir": "hindi/data/processed/combined",
        "bin_out_dir": "hindi/data/processed/bin",
        # report/phase1_report.md sec.5's tokenizer-measured "Total tokens" --
        # despite the ambiguous name, this is the TRAIN split's token count
        # (it's the split the tokenizer trains on and the manual-fraction
        # verification is computed over), not train+val+test summed. Confirmed
        # empirically: dividing Phase 1's reported per-split char counts
        # (sec.4) by the tokenizer's measured avg. chars/token (sec.6) lands
        # within ~0.3% of each split's actual token count on a real run.
        "expected_train_tokens": 490_343_542,
    },
    "nepali": {
        "tokenizer_model": "nepali/tokenizer/nepali_bpe.model",
        "combined_dir": "nepali/data/processed/combined",
        "bin_out_dir": "nepali/data/processed/bin",
        "expected_train_tokens": 545_272_781,
    },
}


def download_drive_folders(folder_ids: list[str], download_root: str, force: bool = False) -> None:
    """Download each Drive folder, skipping any that already have content on
    disk from a previous (even partially-failed) run.

    This matters because gdown.download_folder re-requests every file from
    scratch on every call -- it has no built-in skip-if-exists behavior for a
    whole-folder download. Retrying a failed run without this check
    re-downloads gigabytes that already succeeded and re-hits Google Drive's
    anonymous-download quota on files that already worked, which is exactly
    what turns one transient failure into a cascading one. If a folder's
    download previously failed partway through, its already-downloaded files
    are still reused here (nothing gets deleted); pass force=True to discard
    and re-fetch everything instead.
    """
    try:
        import gdown
    except ImportError:
        print("gdown not installed -- run `pip install gdown` first", file=sys.stderr)
        raise

    os.makedirs(download_root, exist_ok=True)
    for folder_id in folder_ids:
        dest = os.path.join(download_root, folder_id)
        if not force and os.path.isdir(dest) and os.listdir(dest):
            print(f"{dest} already has content -- skipping re-download (pass --force-redownload to override)")
            continue

        print(f"downloading Drive folder {folder_id} -> {dest}")
        try:
            gdown.download_folder(id=folder_id, output=dest, quiet=False, use_cookies=False)
        except Exception as e:  # noqa: BLE001 -- deliberately broad: any gdown failure should be non-fatal here
            print(
                f"WARNING: download of folder {folder_id} raised {type(e).__name__}: {e}\n"
                "Continuing with whatever was downloaded before the failure -- "
                "the reassembly/combine steps below will report exactly what's still missing, "
                "and re-running this same command will resume from here without re-fetching "
                "what already succeeded."
            )


def merge_processed_trees(download_root: str) -> str:
    """Union every 'processed' directory found under download_root into one
    unified tree at download_root/_merged_processed, and return its path.

    Hindi's Drive data lives in a single self-contained folder, but Nepali's
    is split across 3 separate --drive-folders (main processed data, public/
    train.txt's split parts, manual/train.txt's split parts) -- each becomes
    its own independent subtree under download_root once downloaded, e.g. one
    holds processed/public/train_parts/REASSEMBLE.txt while a *different* one
    holds processed/public/train_parts/part_aa..part_ai. Picking just one of
    these trees (the previous behavior) silently discards whatever the others
    contributed -- observed directly: reassembly failed because REASSEMBLE.txt
    and its part_* files were never in the same directory on disk, and
    combined/*.txt never got built because public/ and the rest of manual/
    were sitting in a different tree from the one picked.

    Uses symlinks rather than copies -- these files are read-only inputs to
    reassembly/combination from here on, and a real copy would double disk
    usage for no benefit. When multiple source trees contribute to the same
    relative subdirectory (e.g. two different folders' public/train_parts/),
    their files end up side by side in one merged directory instead of one
    silently overwriting or hiding the other.
    """
    merged_root = os.path.join(download_root, "_merged_processed")
    if os.path.exists(merged_root):
        shutil.rmtree(merged_root)  # rebuilt fresh each run -- just symlinks, cheap
    os.makedirs(merged_root)

    source_roots = [
        p for p in glob.glob(os.path.join(download_root, "**", "processed"), recursive=True)
        if merged_root not in p
    ]
    if not source_roots:
        raise FileNotFoundError(f"could not find any 'processed' directory under {download_root}")
    print(f"merging {len(source_roots)} 'processed' tree(s) found under {download_root}:")
    for r in source_roots:
        print(f"  - {r}")

    for src_root in source_roots:
        for dirpath, _dirnames, filenames in os.walk(src_root):
            rel = os.path.relpath(dirpath, src_root)
            dest_dir = merged_root if rel == "." else os.path.join(merged_root, rel)
            os.makedirs(dest_dir, exist_ok=True)
            for fname in filenames:
                dest_file = os.path.join(dest_dir, fname)
                if not os.path.exists(dest_file):
                    os.symlink(os.path.abspath(os.path.join(dirpath, fname)), dest_file)
    return merged_root


def reassemble_split_files(processed_root: str) -> None:
    """Find every REASSEMBLE.txt under processed_root (the merged tree from
    merge_processed_trees) and reconstruct the original file it describes by
    concatenating that directory's part_* files in sorted order -- mirrors
    the `cat part_* > original_filename` one-liner each REASSEMBLE.txt
    documents, but done in Python (no shell=True on downloaded content) and
    reading the target filename out of the file's own text rather than
    assuming a fixed naming convention.
    """
    for reassemble_path in glob.glob(os.path.join(processed_root, "**", "REASSEMBLE.txt"), recursive=True):
        part_dir = os.path.dirname(reassemble_path)
        with open(reassemble_path, encoding="utf-8") as f:
            instructions = f.read()

        # The reconstruction command is one line among others (a `cat part_aa
        # ... > train.txt` line followed by explanatory prose), so scan line
        # by line for the "cat ... > <name>" line rather than anchoring a
        # regex to the end of the whole file.
        target_name = None
        for line in instructions.splitlines():
            line = line.strip()
            if line.startswith("cat ") and ">" in line:
                target_name = line.rsplit(">", 1)[1].strip()
                break
        if target_name is None:
            print(f"WARNING: could not parse target filename out of {reassemble_path}, skipping")
            continue

        parts = sorted(glob.glob(os.path.join(part_dir, "part_*")))
        if not parts:
            print(f"WARNING: no part_* files found next to {reassemble_path}, skipping")
            continue

        # Original file goes one level up from the *_parts directory it was
        # split into, matching the README's described layout.
        target_path = os.path.join(os.path.dirname(part_dir), target_name)
        print(f"reassembling {len(parts)} parts -> {target_path}")
        with open(target_path, "wb") as out_f:
            for part in parts:
                with open(part, "rb") as in_f:
                    out_f.write(in_f.read())


def regenerate_combined_splits(processed_root: str, combined_out_dir: str) -> None:
    """combined/{train,val,test}.txt = manual/{split}.txt + public/{split}.txt
    concatenated, per report/phase1_report.md's documented convention (not
    stored a third time on Drive)."""
    os.makedirs(combined_out_dir, exist_ok=True)
    manual_dir = os.path.join(processed_root, "manual")
    public_dir = os.path.join(processed_root, "public")

    for split in ("train", "val", "test"):
        out_path = os.path.join(combined_out_dir, f"{split}.txt")
        manual_path = os.path.join(manual_dir, f"{split}.txt")
        public_path = os.path.join(public_dir, f"{split}.txt")

        if os.path.exists(out_path):
            print(f"combined/{split}.txt already present, skipping regeneration")
            continue
        if not (os.path.exists(manual_path) and os.path.exists(public_path)):
            print(f"WARNING: missing {manual_path} or {public_path}, cannot build combined/{split}.txt")
            continue

        print(f"building {out_path} from manual/{split}.txt + public/{split}.txt")
        with open(out_path, "wb") as out_f:
            for src in (manual_path, public_path):
                with open(src, "rb") as in_f:
                    out_f.write(in_f.read())


def verify_token_count(bin_out_dir: str, expected_train_tokens: int) -> None:
    """Sanity-check the tokenized train split against report/phase1_report.md's
    independently-computed train-token count, as a cheap integrity check that
    doesn't require re-tokenizing or checksumming the original Drive files.

    Only train.bin is compared against expected_train_tokens -- that figure
    (report/phase1_report.md sec.5) was computed over the train split alone,
    not train+val+test summed, so comparing the full three-split sum against
    it (as an earlier version of this function did) produces a false ~11%
    "excess" warning on perfectly correctly-tokenized data (val+test are
    genuinely additional tokens on top of a correctly-sized train split, not
    an inflation of it). val/test counts are still printed for visibility,
    just without an independent reference to check them against.

    Each token is one uint16 (2 bytes, see train/dataset.py's DTYPE), so a
    split's token count is just its .bin file size / 2 -- no need to load
    the arrays into memory to count them.

    A meaningful shortfall suggests truncated/missing data (e.g. a part file
    cut short by a dropped connection); a meaningful excess suggests
    accidental duplication somewhere upstream. Either is worth investigating
    before spending GPU time training on this data -- this is a warning, not
    a hard failure, since some drift from re-tokenizing with the same model
    is expected to be near-zero but not necessarily bit-exact.
    """
    def token_count(split: str) -> int:
        bin_path = os.path.join(bin_out_dir, f"{split}.bin")
        return os.path.getsize(bin_path) // 2 if os.path.exists(bin_path) else 0

    train_tokens = token_count("train")
    diff_pct = 100 * (train_tokens - expected_train_tokens) / expected_train_tokens
    print(
        f"\nIntegrity check (train split): {train_tokens:,} tokens tokenized "
        f"vs {expected_train_tokens:,} expected from report/phase1_report.md ({diff_pct:+.2f}%)"
    )
    if abs(diff_pct) > 2:
        print(
            "WARNING: more than 2% off the expected train-split token count -- possible "
            "truncated download, missing split, or duplicated content. Investigate before "
            "spending GPU time training on this data."
        )
    else:
        print("Within expected range -- train split looks intact.")

    for split in ("val", "test"):
        print(f"  {split}: {token_count(split):,} tokens (no independent Phase 1 reference to compare against)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=["hindi", "nepali"], required=True)
    parser.add_argument("--drive-folders", nargs="+", required=True, help="Drive folder IDs to download")
    parser.add_argument("--download-root", default=None, help="default: /kaggle/working/<lang>_drive_download")
    parser.add_argument(
        "--force-redownload", action="store_true",
        help="re-download every folder from scratch instead of reusing already-downloaded content",
    )
    args = parser.parse_args()

    cfg = LANG_CONFIG[args.lang]
    download_root = args.download_root or f"/kaggle/working/{args.lang}_drive_download"

    download_drive_folders(args.drive_folders, download_root, force=args.force_redownload)

    processed_root = merge_processed_trees(download_root)
    reassemble_split_files(processed_root)
    regenerate_combined_splits(processed_root, cfg["combined_dir"])

    # Tokenizer files are small enough to already be committed to git (unlike
    # the raw/processed corpora), so they're already sitting in the cloned
    # repo -- no need to hunt for them in the Drive download tree.
    tokenizer_model = cfg["tokenizer_model"]
    print(f"using tokenizer model: {tokenizer_model}")

    prepare_data_script = os.path.join(args.lang, "train", "prepare_data.py")
    subprocess.run(
        [
            sys.executable,
            prepare_data_script,
            "--split-dir", cfg["combined_dir"],
            "--tokenizer", tokenizer_model,
            "--out-dir", cfg["bin_out_dir"],
        ],
        check=True,
    )

    print(f"\ndone -- tokenized binaries in {cfg['bin_out_dir']}")
    verify_token_count(cfg["bin_out_dir"], cfg["expected_train_tokens"])
    print("\nNext: Kaggle notebook -> Save Version -> Save & Run All, so this output becomes a reusable Kaggle Dataset.")


if __name__ == "__main__":
    main()
