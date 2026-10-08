#!/usr/bin/env python
"""Remove done log entries for lost GIDs so they can be reprocessed."""
import os, glob

DONE_DIR = "/home/yuanbian/project/LyC/tables/done_logs_pipeline_both"
LOST_FILE = os.path.join(DONE_DIR, "lost_gids_snap116.txt")
SNAP = 116

def main():
    # Load lost GIDs
    print("Loading lost GIDs...")
    with open(LOST_FILE) as f:
        lost_gids = set(int(line.strip()) for line in f if line.strip())
    print(f"Lost GIDs to clear: {len(lost_gids):,}")

    # Process each done log file
    pattern = os.path.join(DONE_DIR, f"done_snap{SNAP}_*.tsv")
    files = sorted(glob.glob(pattern))
    print(f"Processing {len(files)} done log files...")

    total_removed = 0
    total_kept = 0
    files_modified = 0

    for fi, fpath in enumerate(files):
        if (fi+1) % 200 == 0:
            print(f"  ...{fi+1}/{len(files)} files, removed {total_removed:,} entries so far")

        with open(fpath) as f:
            lines = f.readlines()

        # First line is header
        header = lines[0] if lines else "gid\tstatus\n"
        kept = [header]
        removed = 0

        for line in lines[1:]:
            parts = line.strip().split('\t')
            if len(parts) >= 2 and parts[0].isdigit():
                gid = int(parts[0])
                if gid in lost_gids:
                    removed += 1
                    continue
            kept.append(line)

        if removed > 0:
            with open(fpath, 'w') as f:
                f.writelines(kept)
            files_modified += 1
            total_removed += removed
            total_kept += len(kept) - 1  # minus header
        else:
            total_kept += len(lines) - 1

    print(f"\n=== Done ===")
    print(f"Files modified: {files_modified}/{len(files)}")
    print(f"Entries removed: {total_removed:,}")
    print(f"Entries kept: {total_kept:,}")

if __name__ == "__main__":
    main()
