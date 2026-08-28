import hashlib
import itertools
import json
import os
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from astropy.io import fits
from joblib import Parallel, delayed, Memory
from tqdm import tqdm
from matplotlib.colors import SymLogNorm
from torch.nn.functional import interpolate
from torch.utils.data import Dataset
import argparse
from pathlib import Path

# Written by transform_data(), read by FitsDataset.compute_statistics()
STATS_FILENAME = "stats.json"


def default_cache_dir():
    """
    Writable location for the dataset-statistics cache, since the dataset root may be read-only.
    """
    env = os.environ.get("ASTRONNOMY_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")
    return Path(xdg).expanduser() / "astronnomy" / "dataset_stats"


def get_rms(data: np.ndarray, maskSup=1e-7):
    """
    find the rms of an array, from Cycil Tasse/kMS

    :param data: numpy array
    :param maskSup: mask threshold

    :return: rms --> rms of image
    """

    mIn = np.ndarray.flatten(data)
    m = mIn[np.abs(mIn) > maskSup]
    rmsold = np.std(m)
    diff = 1e-1
    cut = 3.0
    med = np.median(m)

    for i in range(10):
        ind = np.where(np.abs(m - med) < rmsold * cut)[0]
        rms = np.std(m[ind])
        if np.abs((rms - rmsold) / rmsold) < diff:
            break
        rmsold = rms

    return rms  # jy/beam


def make_image(imdat, plotname):
    """
    Make an image of data
    """
    plt.imshow(imdat)
    # plt.colorbar()
    # plt.clim(0, 1)
    plt.savefig(plotname)
    plt.close()


def get_pixel_scale(hdul):
    """
    Get the pixel scale from a FITS file.

    Parameters
    ----------
    hdul : astropy.io.fits.HDUList
        Opened FITS file.

    Returns
    -------
    pixel_scale_arcsec : float
        Pixel scale in arcseconds per pixel.
    """
    return abs(hdul[0].header["CDELT1"]) * 3600


def crop(data):
    """
    Crop image
    """
    width, height = list(np.array(data.shape) // 2)

    half_width = width // 2
    half_height = height // 2
    x, y = half_width * 2, half_height * 2

    x_min = max(x - half_width, 0)
    x_max = min(x + half_width, data.shape[1])
    y_min = max(y - half_height, 0)
    y_max = min(y + half_height, data.shape[0])

    cutout = data[y_min:y_max, x_min:x_max]
    return cutout


def normalize_fits(image_data: np.ndarray):
    image_data = image_data.squeeze()

    # Pre-processing
    rms = get_rms(image_data)
    norm_f = SymLogNorm(
        linthresh=rms * 2, linscale=2, vmin=-rms, vmax=rms * 50000, base=10
    )

    image_data = norm_f(image_data)

    image_data = image_data - image_data.min()
    image_data = np.clip(image_data, a_min=0, a_max=1)

    return image_data[..., None]


def transform_data(
    root_dir,
    out_dir=None,
    classes=("continue", "stop"),
    modes=("", "_val"),
    max_scale=0.2,
    resize=2048,
    dtype="float16",
    print_stats=False,
):
    """
    Convert FITS files into preprocessed .npy arrays, resized once, here.

    Doing the resize at preprocessing time keeps it out of the dataloader, where it dominated
    the per-sample cost. Dataset statistics are accumulated in the same pass and written to
    <out_dir>/STATS_FILENAME, so training does not need a separate pass over the data either.
    """
    root_dir = Path(root_dir)
    assert root_dir.exists()
    out_dir = Path(out_dir) if out_dir is not None else root_dir
    np_dtype = np.dtype(dtype)

    def process_fits(fits_path, out_path, mode_key):
        with fits.open(fits_path) as hdul:
            image_data = hdul[0].data.squeeze()
            pixel_scale = get_pixel_scale(hdul)

        if pixel_scale >= max_scale:
            print(f"Skipping {fits_path.name}. Improper pixel scale: {pixel_scale:.6f} arcsec/pixel >= max_scale {max_scale:.6f} arcsec/pixel.")
            return None

        # Set NaNs to 0
        image_data = np.nan_to_num(image_data, nan=0)
        # SymLogNorm hands back a MaskedArray; drop the (all-false) mask so np.save can write it
        transformed = np.asarray(normalize_fits(image_data)[..., 0])
        native_size = transformed.shape[-1]

        if resize and resize != native_size:
            # antialias=True is the low-pass prefilter that actually prevents aliasing
            # (torch's equivalent of skimage's anti_aliasing_sigma=(s-1)/2). It is a no-op
            # when upsampling.
            resized = interpolate(
                torch.from_numpy(transformed)[None, None],
                size=(resize, resize),
                mode="bilinear",
                antialias=True,
                align_corners=False,
            )
            transformed = resized[0, 0].numpy()

        transformed = transformed.astype(np_dtype)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, transformed[..., None])

        # Statistics are accumulated on exactly the array that was stored, so the sidecar
        # can never drift from what the dataloader serves.
        as_f64 = transformed.astype(np.float64)
        return {
            "mode": mode_key,
            "mean": as_f64.mean(),
            "sum_sq": (as_f64**2).sum(),
            "n_pixels": as_f64.size,
            "native_size": native_size,
            "stored_size": transformed.shape[-1],
        }

    tasks = [
        (
            fits_path,
            out_dir / (cls + mode) / (fits_path.stem + ".npy"),
            "train" if mode == "" else "val",
        )
        for cls, mode in itertools.product(classes, modes)
        for fits_path in sorted((root_dir / (cls + mode)).glob("*.fits"))
    ]

    results = Parallel(
        n_jobs=len(os.sched_getaffinity(0)),
        batch_size=1,
        return_as="generator_unordered",
    )(delayed(process_fits)(*task) for task in tasks)

    accumulators = {}
    sizes = {}
    for result in tqdm(
        results, total=len(tasks), desc="Processing FITS files", dynamic_ncols=True
    ):
        if result is None:
            continue
        acc = accumulators.setdefault(
            result["mode"], {"means": [], "sum_sq": 0.0, "n_pixels": 0, "n": 0}
        )
        acc["means"].append(result["mean"])
        acc["sum_sq"] += result["sum_sq"]
        acc["n_pixels"] += result["n_pixels"]
        acc["n"] += 1
        sizes = {
            "native_size": result["native_size"],
            "resize": result["stored_size"],
        }

    stats = {
        **sizes,
        "dtype": np_dtype.name,
        "antialias": True,
        "n": {mode_key: acc["n"] for mode_key, acc in accumulators.items()},
    }
    for mode_key, acc in accumulators.items():
        mean = float(np.mean(acc["means"]))
        variance = acc["sum_sq"] / acc["n_pixels"] - mean**2
        stats[mode_key] = {"mean": [mean], "std": [float(np.sqrt(max(variance, 0.0)))]}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / STATS_FILENAME).write_text(json.dumps(stats, indent=2))
    if print_stats:
        print(json.dumps(stats, indent=2))
    return stats


def detect_ext(folders):
    """
    Prefer the preprocessed .npy arrays, fall back to the older compressed .npz files.
    """
    for ext in (".npy", ".npz"):
        if all(any(folder.glob("*" + ext)) for folder in folders):
            return ext
    return None


def load_image(path):
    """
    Read a stored image, supporting both the .npy arrays and the older .npz files.
    """
    array = np.load(path)
    return array if isinstance(array, np.ndarray) else array["arr_0"]


class FitsDataset(Dataset):
    def __init__(self, root_dir, mode: str ="train", resize: int=None, cache_dir=None):
        """
        Args:
            root_dir (string): Directory with good/bad folders in it.
            mode (string): "train" or "val"
            resize (int): Resize images to this size. Defaults to None: images are served at the
                size they were stored at, since transform_data() does the resizing.
            cache_dir (string): Directory for the dataset-statistics cache. Defaults to the user
                cache dir, see default_cache_dir(). Use this when root_dir is read-only.
        """

        modes = ("train", "val")
        assert mode in modes

        classes = {"stop": 0, "continue": 1}

        root_dir = Path(root_dir)
        assert root_dir.exists(), f"'{root_dir}' doesn't exist!"

        self.root_dir = root_dir
        self.resize = resize
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()

        folders = [
            root_dir / (cls + ("" if mode == "train" else "_val")) for cls in classes
        ]
        for folder in folders:
            assert (
                folder.exists()
            ), f"root folder doesn't exist, got: '{str(folder.resolve())}'"

        ext = detect_ext(folders)
        assert ext is not None, (
            "no '.npy' or '.npz' files were found in "
            f"{[str(folder.resolve()) for folder in folders]}"
        )
        glob_ext = "*" + ext
        self.ext = ext

        # Yes this code is way overengineered. Yes I also derive pleasure from writing it :) - RJS
        #
        # Actual documentation:
        # You want all 'self.x' variables to be non-python objects such as numpy arrays,
        # otherwise you get memory leaks in the PyTorch dataloader
        self.data_paths, self.labels = map(
            np.asarray,
            list(
                zip(
                    *(
                        (str(file), val)
                        for cls, val in classes.items()
                        for file in (
                            root_dir / (cls + ("" if mode == "train" else "_val"))
                        ).glob(glob_ext)
                    )
                )
            ),
        )

        assert len(self.data_paths) > 0
        self.sources = ", ".join(
            sorted([str(elem).split("/")[-1].strip(ext) for elem in self.data_paths])
        )
        self.mode = mode
        _, counts = np.unique(self.labels, return_counts=True)
        self.label_ratio = counts[0] / counts[1]
        # print(f'{mode}: using the following sources: {sources}')

    def compute_statistics(self, normalize):
        sidecar = self._sidecar_statistics(normalize)
        if sidecar is not None:
            self.mean, self.std = sidecar
            return self.mean, self.std

        cache = Memory(location=self.cache_dir, verbose=0)
        cached_compute = cache.cache(
            FitsDataset._compute_statistics_parallel, ignore=["data_paths"]
        )
        self.mean, self.std = cached_compute(
            list(self.data_paths), self.resize, normalize, cache_key=self._cache_key()
        )
        return self.mean, self.std

    def _sidecar_statistics(self, normalize):
        """
        Statistics written by transform_data(). They describe exactly the arrays on disk, so no
        pass over the dataset is needed. normalize == 2 (log domain) is not covered and falls
        back to computing.
        """
        if not normalize or normalize == 2:
            return None

        stats_path = self.root_dir / STATS_FILENAME
        if not stats_path.exists():
            return None

        entry = json.loads(stats_path.read_text()).get(self.mode)
        if entry is None:
            return None

        return torch.asarray(entry["mean"]), torch.asarray(entry["std"])

    def _cache_key(self):
        """
        Digest of the dataset contents that does not depend on where the files are staged,
        so a cache built on the shared filesystem still hits after the data is copied to
        node-local storage.
        """
        names = sorted(Path(path).name for path in self.data_paths)
        return hashlib.sha256("\n".join(names).encode()).hexdigest()

    # For caching
    def __reduce__(self):
        return (
            self.__class__,
            (self.labels, self.mode, self.label_ratio, self.sources),
        )

    @staticmethod
    def _compute_statistics_parallel(
        data_paths, resize, normalize, cache_key=None, verbose=True
    ):
        # cache_key is unused: it only exists so joblib keys on the dataset contents
        # instead of on the absolute paths in data_paths (which are ignored in the hash).
        if not normalize:
            return torch.asarray([0]), torch.asarray([1])

        n_workers = min(len(os.sched_getaffinity(0)), len(data_paths))
        f = (lambda x: torch.log(x + 1e-10)) if normalize == 2 else lambda x: x

        def process_one(path):
            try:
                img = load_image(path)
            except:
                raise RuntimeError(f"Failed to load {path}")
            img = FitsDataset.transform_data(img, resize)
            # accumulate in float32: summing ~1e6 squares in bfloat16 loses most of the mantissa
            img = f(img).to(torch.float32)
            return (
                torch.mean(img, dim=(1, 2)),
                (img**2).sum(dim=(1, 2)),
                img.shape[1] * img.shape[2],
            )

        # one task per file so workers pull from the queue instead of being handed a fixed
        # chunk; generator_unordered yields each result the moment it lands, which is what
        # drives the progress bar
        results = Parallel(
            n_jobs=n_workers, batch_size=1, return_as="generator_unordered"
        )(delayed(process_one)(path) for path in data_paths)

        means, sums_sq, pixel_counts = zip(
            *tqdm(
                results,
                total=len(data_paths),
                desc="Computing dataset statistics",
                disable=not verbose,
                dynamic_ncols=True,
            )
        )

        mean = torch.stack(means).mean(0)
        sums_sq = torch.stack(sums_sq).sum(0)
        variance = (sums_sq / sum(pixel_counts)) - (mean**2)
        return mean, torch.sqrt(variance)

    @staticmethod
    def _compute_statistics(loader, normalize, verbose=True):
        if verbose:
            print("Computing dataset statistics")
        if not normalize:
            return torch.asarray([0]), torch.asarray([1])

        means = []
        sums_of_squares = []
        f = (lambda x: torch.log(x + 1e-10)) if normalize == 2 else lambda x: x
        for i, (imgs, *_) in enumerate(loader):
            imgs = f(imgs)
            means.append(torch.mean(imgs, dim=(1, 2)))
            sums_of_squares.append((imgs**2).sum(dim=(1, 2)))

        mean = torch.stack(means).mean(0)
        sums_of_squares = torch.stack(sums_of_squares).sum(0)
        variance = (sums_of_squares / (len(loader) * imgs.shape[1] * imgs.shape[2])) - (
            mean**2
        )
        if verbose:
            print("Finished Computing dataset statistics")
        return mean, torch.sqrt(variance)

    @staticmethod
    def transform_data(image_data, resize=None):
        """
        Turn a stored array into a tensor.

        Resizing is done once, in transform_data() at preprocessing time, so this only resamples
        when an explicit size is requested that differs from what is stored.
        """

        image_data = torch.from_numpy(image_data).to(torch.bfloat16)
        image_data = torch.movedim(image_data, -1, 0)
        if resize is not None and resize != image_data.shape[-1]:
            image_data = (
                interpolate(
                    image_data.unsqueeze(0).to(torch.float32),
                    size=(resize, resize),
                    mode="bilinear",
                    antialias=True,
                    align_corners=False,
                )
                .squeeze(0)
                .to(torch.bfloat16)
            )

        return image_data

    @lru_cache(maxsize=1)
    def __len__(self):
        return len(self.data_paths)

    def __getitem__(self, idx):

        npy_path = self.data_paths[idx]
        label = self.labels[idx]
        image_data = load_image(npy_path)

        # Pre-processing
        image_data = self.transform_data(image_data, self.resize)

        return image_data, label


def make_histogram(root_dir):
    root_dir = Path(root_dir)
    assert root_dir.exists(), f"'{root_dir}' doesn't exist!"

    ext = ".npz"
    glob_ext = "*" + ext

    classes = {"stop": 0, "continue": 1}
    file_paths = []
    for mode in ["train", "val"]:
        for folder in (
            root_dir / (cls + ("" if mode == "train" else "_val")) for cls in classes
        ):
            assert (
                folder.exists()
            ), f"root folder doesn't exist, got: '{str(folder.resolve())}'"
            assert (
                len(list(folder.glob(glob_ext))) > 0
            ), f"no '{ext}' files were found in '{str(folder.resolve())}'"

            # Yes this code is way overengineered. Yes I also derive pleasure from writing it :) - RJS
            #
            # Actual documentation:
            # You want all 'self.x' variables to be non-python objects such as numpy arrays,
            # otherwise you get memory leaks in the PyTorch dataloader
        file_paths += [
            str(file)
            for cls, _ in classes.items()
            for file in (root_dir / (cls + ("" if mode == "train" else "_val"))).glob(
                glob_ext
            )
        ]

    result = np.asarray(
        list(
            map(
                lambda file_path: file_path.split("/")[-1].split("_")[0].split("-")[0],
                file_paths,
            )
        )
    )
    unique, inverse, counts = np.unique(result, return_inverse=True, return_counts=True)
    print(f"number of unique stations: {len(unique)}")
    plt.ylabel("Count")
    plt.xlabel("Number of images per station")
    plt.hist(counts, bins=len(np.unique(counts)))
    plt.savefig("image_count_histogram.png")

    plt.hist(inverse, bins=len(unique))
    plt.ylabel("Number of images")
    plt.xlabel("Station")
    plt.savefig("images_per_station.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root_dir", type=Path)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Where to write the .npy arrays and stats.json. Defaults to root_dir.",
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=2048,
        help="Store images at this size, downsampled with an antialiasing filter (default: 2048, the native size)",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=["float16", "float32"],
        help="Storage dtype (default: float16)",
    )
    parser.add_argument(
        "--max-scale",
        type=float,
        default=0.2,
        help="Skip images with a pixel scale of at least this many arcsec/pixel",
    )
    parser.add_argument(
        "--print-stats",
        action="store_true",
        help="Print the computed dataset statistics when done",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["continue", "stop"],
        help="List of classes to process",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["", "_val"],
        help="List of classes to process",
    )
    args = parser.parse_args()
    # exit()

    transform_data(**vars(args))
