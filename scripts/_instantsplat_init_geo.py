"""Run InstantSplat's init_geo.py on exactly the images in <source>/images (all of them are training views).

Called by run_instantsplat.py with the InstantSplat checkout as the working directory.
InstantSplat picks its own train/test split inside init_geo.py; here every exported image
is a training view (our split), so its split function is replaced before the script runs.
It still writes initial test poses (sparse_<n>/1), which need at least one image; we never
use them.
"""

import runpy
import sys

sys.path.insert(0, ".")
import utils.sfm_utils as sfm_utils  # noqa: E402  (InstantSplat's module)


def all_train(image_files, llffhold=8, n_views=None, verbose=True):
    files = list(image_files)
    if n_views is not None and n_views != len(files):
        raise SystemExit(f"expected {n_views} exported training images, found {len(files)}")
    return files, files[:1]


sfm_utils.split_train_test = all_train
sys.argv = ["init_geo.py", *sys.argv[1:]]
runpy.run_path("init_geo.py", run_name="__main__")
