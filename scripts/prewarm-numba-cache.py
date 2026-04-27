"""Pre-warm numba's JIT cache by running UMAP once on a tiny dataset.

Invoked by scripts/build-macos.sh (and build-windows.ps1) AFTER Nuitka
produces the bundle. We set NUMBA_CACHE_DIR to a dedicated build-time
directory so the resulting .nbc/.nbi files are easy to locate and ship
inside the bundle at Contents/Resources/numba-cache-prebuilt/.

On the user's machine at first launch, backend/launcher.py seeds the
per-user NUMBA_CACHE_DIR from that prebuilt directory, so the first
UMAP run is already fast — no 30-60s JIT compile hit.

Usage:
    python scripts/prewarm-numba-cache.py <output_dir>

Output: populates <output_dir> with .nbc / .nbi cache files.

Note: the resulting cache is specific to the Python/numba/llvmlite/CPU-
feature combination used at build time. We ship per-arch (arm64 vs
x86_64) builds so this is not a portability issue in practice.
"""

import os
import sys
import time
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: prewarm-numba-cache.py <output_dir>", file=sys.stderr)
        return 1
    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NUMBA_CACHE_DIR"] = str(out_dir)

    import numpy as np

    # Import umap AFTER setting NUMBA_CACHE_DIR so its @njit decorations
    # save into our target dir.
    print(f"[prewarm] NUMBA_CACHE_DIR={out_dir}")
    import umap

    # Run a TINY UMAP that still touches all the main @njit functions
    # in pynndescent + umap.layouts. Size must be > n_neighbors (15) and
    # big enough that UMAP doesn't short-circuit to dense mode.
    rng = np.random.default_rng(0)
    X = rng.standard_normal(size=(500, 20)).astype(np.float32)

    t0 = time.time()
    reducer = umap.UMAP(
        n_neighbors=15,
        n_components=2,
        min_dist=0.1,
        random_state=None,  # allow multi-threaded path
        n_jobs=-1,
        low_memory=False,
        n_epochs=50,  # fewer epochs = faster warm; JIT is unchanged
    )
    reducer.fit_transform(X)
    t_total = time.time() - t0
    print(f"[prewarm] fit_transform done in {t_total:.1f}s")

    # Also exercise cosine metric since the UI offers it and it uses
    # different numba overloads under the hood.
    try:
        umap.UMAP(
            n_neighbors=15, metric="cosine", random_state=None,
            n_jobs=-1, low_memory=False, n_epochs=30,
        ).fit_transform(X)
        print("[prewarm] cosine metric warmed")
    except Exception as exc:  # noqa: BLE001
        print(f"[prewarm] cosine warmup skipped: {exc}", file=sys.stderr)

    nbc = list(out_dir.rglob("*.nbc"))
    nbi = list(out_dir.rglob("*.nbi"))
    print(f"[prewarm] wrote {len(nbc)} .nbc + {len(nbi)} .nbi files "
          f"({sum(p.stat().st_size for p in nbc + nbi) / 1024 / 1024:.1f} MB)")
    if not nbc:
        print("[prewarm] WARNING: no .nbc files produced — cache will be empty",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
