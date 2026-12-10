# SPDX-FileCopyrightText: 2026 Valeo
# SPDX-License-Identifier: Apache-2.0

"""Prepare checkpoints for a GitHub release: split any file over GitHub's 2 GiB asset limit into parts,
write SHA256SUMS, and print the ``argus.hub.WEIGHTS`` entries to paste.

    python tools/make_release.py --tag v1.0.0 --out release/ argus_dinov2_vits14.pth argus_dinov2_vitb14.pth
    gh release upload v1.0.0 release/*          # by hand, once the release is approved

Parts are cut as ``split -b`` cuts them (``<name>.part_aa``, ``part_ab``, ...), and the SHA-256 recorded for a split
checkpoint is the whole file's, checked by ``argus.hub.fetch`` after it joins the parts.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from argus.hub import part_suffixes, sha256  # noqa: E402

#: Below GitHub's 2 GiB per-asset limit, with room to spare.
PART_BYTES = 1_900_000_000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--tag", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--part-bytes", type=int, default=PART_BYTES)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    sums, entries = [], []
    for src in args.files:
        name = os.path.basename(src)
        size = os.path.getsize(src)
        digest = sha256(src)
        n = max(1, -(-size // args.part_bytes))
        if n == 1:
            shutil.copyfile(src, os.path.join(args.out, name))
            sums.append(f"{digest}  {name}")
        else:
            with open(src, "rb") as f:
                for suffix in part_suffixes(n):
                    part = f"{name}.part_{suffix}"
                    with open(os.path.join(args.out, part), "wb") as out:
                        out.write(f.read(args.part_bytes))
                    sums.append(f"{sha256(os.path.join(args.out, part))}  {part}")
            sums.append(f"{digest}  {name} (joined)")
        model = os.path.splitext(name)[0]
        entries.append(f'    "{model}": Asset("{name}", "{args.tag}", "{digest}", parts={n}),')
        print(f"{name}: {size / 1e6:.1f} MB, {n} part(s), sha256 {digest}")
    with open(os.path.join(args.out, "SHA256SUMS"), "w") as f:
        f.write("\n".join(sums) + "\n")
    print("\nargus/hub.py WEIGHTS entries:\n" + "\n".join(entries))


if __name__ == "__main__":
    main()
