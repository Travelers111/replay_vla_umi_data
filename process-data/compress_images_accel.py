#!/usr/bin/env python3
"""Accelerated in-place JPEG compression of RGB image datasets in collection_*.hdf5.

Same per-file behavior as compress_images.py, but processes multiple files
concurrently using a ProcessPoolExecutor and pipelines read/encode/write
within each file so encoding workers don't starve while HDF5 I/O runs.
"""

import os
import sys
import glob
import time
import random
import signal
import ctypes
import threading
import queue
import argparse
import h5py
import numpy as np
import cv2
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

# PR_SET_PDEATHSIG: ask the kernel to send us a signal when our parent dies, so
# orphaned workers don't keep holding file handles after the launcher exits.
_PR_SET_PDEATHSIG = 1
try:
    _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
except OSError:
    _LIBC = None


def _set_parent_death_signal(sig: int = signal.SIGTERM) -> None:
    if _LIBC is None:
        return
    _LIBC.prctl(_PR_SET_PDEATHSIG, sig, 0, 0, 0)

# ── Configuration ──────────────────────────────────────────────
DATA_DIR_DEFAULT = Path("/media/midea/eai-16/ftumi_data/wiping_blackboard_xs_20260408_a_prac/demo/")
JPEG_QUALITY = 80
CAMERA_QUALITY = {
    "cam_xense_left": 90,
    "cam_xense_right": 90,
}
IMAGE_GROUP = "observations/images"
SAMPLES_PER_DATASET = 3
BATCH_SIZE = 128

try:
    _AVAIL_CPUS = len(os.sched_getaffinity(0))
except AttributeError:
    _AVAIL_CPUS = os.cpu_count() or 4


class StopRequested(Exception):
    pass


# ── Helpers (run inside worker process) ────────────────────────

def is_rgb_image_dataset(name: str, obj) -> bool:
    if not isinstance(obj, h5py.Dataset):
        return False
    if not name.startswith(IMAGE_GROUP + "/"):
        return False
    if name.endswith("_depth"):
        return False
    return obj.dtype == np.uint8 and obj.ndim == 4 and obj.shape[-1] == 3


def copy_item(src_obj, dst_parent: h5py.Group, name: str):
    src_obj.file.copy(src_obj.name, dst_parent, name=name)


def encode_rgb_dataset_pipelined(
    src_ds: h5py.Dataset,
    dst_group: h5py.Group,
    leaf_name: str,
    quality: int,
    encode_threads: int,
) -> int:
    """JPEG-encode every frame; overlap HDF5 read/encode/write via a small queue.

    Stage 1 (reader thread): bulk-read the next batch from src_ds.
    Stage 2 (main thread):   parallel cv2.imencode with a ThreadPool.
    Stage 3 (writer thread): bulk-write encoded vlen objects to dst_ds.

    Queue depth = 2 batches ⇒ at most ~3 batches resident in RAM at once.
    """
    N, H, W, C = src_ds.shape
    vlen = h5py.vlen_dtype(np.dtype("uint8"))
    dst_ds = dst_group.create_dataset(leaf_name, shape=(N,), dtype=vlen)

    encode_params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]

    def encode_one(frame: np.ndarray) -> np.ndarray:
        ok, buf = cv2.imencode(".jpg", frame, encode_params)
        if not ok:
            raise RuntimeError("cv2.imencode failed")
        return np.asarray(buf, dtype=np.uint8).ravel()

    read_q: queue.Queue = queue.Queue(maxsize=2)   # (start, end, frames) or None
    write_q: queue.Queue = queue.Queue(maxsize=2)  # (start, end, out) or None
    error_box = {"err": None}

    def reader():
        try:
            for start in range(0, N, BATCH_SIZE):
                end = min(start + BATCH_SIZE, N)
                frames = src_ds[start:end]
                read_q.put((start, end, frames))
        except Exception as e:
            error_box["err"] = e
        finally:
            read_q.put(None)

    def writer():
        try:
            while True:
                item = write_q.get()
                if item is None:
                    return
                start, end, out = item
                for k in range(end - start):
                    dst_ds[start + k] = out[k]
        except Exception as e:
            error_box["err"] = e

    rd = threading.Thread(target=reader, daemon=True)
    wr = threading.Thread(target=writer, daemon=True)
    rd.start()
    wr.start()

    total_bytes = 0
    try:
        with ThreadPoolExecutor(max_workers=encode_threads) as ex:
            while True:
                if error_box["err"] is not None:
                    raise error_box["err"]
                item = read_q.get()
                if item is None:
                    break
                start, end, frames = item
                encoded = list(ex.map(encode_one, frames))
                out = np.empty(end - start, dtype=object)
                for j, e in enumerate(encoded):
                    out[j] = e
                    total_bytes += e.nbytes
                write_q.put((start, end, out))
    finally:
        write_q.put(None)
        rd.join()
        wr.join()

    if error_box["err"] is not None:
        raise error_box["err"]

    dst_ds.attrs["image_encoding"] = "jpeg"
    dst_ds.attrs["jpeg_quality"] = int(quality)
    dst_ds.attrs["original_shape"] = np.array([N, H, W, C], dtype=np.int64)
    dst_ds.attrs["color_order"] = "bgr"
    return total_bytes


def build_compressed_file(src_path: str, dst_path: str, quality: int, encode_threads: int):
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        for top_key in src.keys():
            if top_key != "observations":
                copy_item(src[top_key], dst, top_key)

        if "observations" in src:
            obs_src = src["observations"]
            obs_dst = dst.create_group("observations")
            for sub_key in obs_src.keys():
                if sub_key != "images":
                    copy_item(obs_src[sub_key], obs_dst, sub_key)

            if "images" in obs_src:
                img_src = obs_src["images"]
                img_dst = obs_dst.create_group("images")
                for leaf in img_src.keys():
                    ds = img_src[leaf]
                    full_name = f"{IMAGE_GROUP}/{leaf}"
                    if is_rgb_image_dataset(full_name, ds):
                        leaf_quality = CAMERA_QUALITY.get(leaf, quality)
                        encode_rgb_dataset_pipelined(ds, img_dst, leaf, leaf_quality, encode_threads)
                    else:
                        copy_item(ds, img_dst, leaf)

        dst.attrs["images_jpeg_compressed"] = True
        dst.attrs["jpeg_quality"] = int(quality)


def is_already_compressed(path: str) -> bool:
    with h5py.File(path, "r") as f:
        if bool(f.attrs.get("images_jpeg_compressed", False)):
            return True
        if IMAGE_GROUP not in f:
            return False
        for leaf in f[IMAGE_GROUP].keys():
            if leaf.endswith("_depth"):
                continue
            ds = f[f"{IMAGE_GROUP}/{leaf}"]
            if ds.attrs.get("image_encoding", b"") in ("jpeg", b"jpeg"):
                return True
    return False


def verify_frame_counts(src_path: str, dst_path: str) -> bool:
    ok_all = True
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "r") as dst:
        if IMAGE_GROUP not in src:
            return True
        if IMAGE_GROUP not in dst:
            return False
        src_keys = set(src[IMAGE_GROUP].keys())
        dst_keys = set(dst[IMAGE_GROUP].keys())
        if src_keys != dst_keys:
            return False
        for leaf in sorted(src_keys):
            src_ds = src[f"{IMAGE_GROUP}/{leaf}"]
            dst_ds = dst[f"{IMAGE_GROUP}/{leaf}"]
            if int(src_ds.shape[0]) != int(dst_ds.shape[0]):
                ok_all = False
                continue
            if dst_ds.attrs.get("image_encoding", b"") in ("jpeg", b"jpeg"):
                if int(dst_ds.attrs["original_shape"][0]) != int(src_ds.shape[0]):
                    ok_all = False
    return ok_all


def verify_samples(path: str, samples: int) -> bool:
    ok_all = True
    with h5py.File(path, "r") as f:
        if IMAGE_GROUP not in f:
            return True
        for leaf in f[IMAGE_GROUP].keys():
            ds = f[f"{IMAGE_GROUP}/{leaf}"]
            if ds.attrs.get("image_encoding", b"") not in ("jpeg", b"jpeg"):
                continue
            N, H, W, C = ds.attrs["original_shape"]
            idxs = random.sample(range(int(N)), min(samples, int(N)))
            for i in idxs:
                buf = np.asarray(ds[i], dtype=np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img is None or img.shape != (int(H), int(W), int(C)):
                    ok_all = False
    return ok_all


def compress_file_in_place(src_path: str, quality: int, encode_threads: int) -> tuple[int, int]:
    src_path = os.path.abspath(src_path)
    tmp_path = src_path + ".tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)

    before = os.path.getsize(src_path)
    success = False
    try:
        build_compressed_file(src_path, tmp_path, quality, encode_threads)
        if not verify_frame_counts(src_path, tmp_path):
            raise RuntimeError("frame count verification failed")
        if not verify_samples(tmp_path, SAMPLES_PER_DATASET):
            raise RuntimeError("sample verification failed")
        st = os.stat(src_path)
        os.chmod(tmp_path, st.st_mode)
        os.replace(tmp_path, src_path)
        success = True
    finally:
        if not success and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    after = os.path.getsize(src_path)
    return before, after


# ── Worker entry point ────────────────────────────────────────

def _worker(args):
    fpath, quality, encode_threads = args
    # Each subprocess: keep cv2 single-thread per call so we don't oversubscribe
    cv2.setNumThreads(1)
    # Suppress SIGINT in workers; main process handles it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # If the launcher dies (e.g. user Ctrl+Cs the shell wrapper), the kernel
    # will deliver SIGTERM here so we don't end up reparented to systemd and
    # keep holding file handles on the data drive.
    _set_parent_death_signal(signal.SIGTERM)
    t0 = time.perf_counter()
    try:
        if is_already_compressed(fpath):
            return (fpath, 0, 0, "skipped", time.perf_counter() - t0, None)
        before, after = compress_file_in_place(fpath, quality, encode_threads)
        return (fpath, before, after, "ok", time.perf_counter() - t0, None)
    except Exception as e:
        return (fpath, 0, 0, "error", time.perf_counter() - t0, repr(e))


# ── Main ───────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR_DEFAULT)
    parser.add_argument("--quality", type=int, default=JPEG_QUALITY)
    parser.add_argument(
        "--file-workers",
        type=int,
        default=max(2, _AVAIL_CPUS // 4),
        help="number of files to process in parallel processes (default: cpus//4)",
    )
    parser.add_argument(
        "--encode-threads",
        type=int,
        default=4,
        help="cv2 encode threads per file (default: 4). Total ≈ file-workers × encode-threads",
    )
    args = parser.parse_args()

    files = sorted(glob.glob(str(args.data_dir / "**" / "collection_*.hdf5"), recursive=True))
    if not files:
        print(f"No collection_*.hdf5 files under {args.data_dir}")
        return

    file_workers = max(1, min(args.file_workers, len(files)))
    encode_threads = max(1, args.encode_threads)

    print(f"Found {len(files)} files under {args.data_dir}")
    print(
        f"file_workers={file_workers}  encode_threads_per_file={encode_threads}  "
        f"effective_concurrency={file_workers * encode_threads}  cpus={_AVAIL_CPUS}"
    )

    total_before = 0
    total_after = 0
    done = 0
    skipped = 0
    failed = []

    t_start = time.perf_counter()
    payload = [(f, args.quality, encode_threads) for f in files]
    with ProcessPoolExecutor(max_workers=file_workers) as ex:
        futures = {ex.submit(_worker, p): p[0] for p in payload}
        for i, fut in enumerate(as_completed(futures), 1):
            fpath, before, after, status, dt, err = fut.result()
            rel = os.path.relpath(fpath, args.data_dir)
            if status == "ok":
                total_before += before
                total_after += after
                done += 1
                saved_pct = (1 - after / before) * 100 if before else 0.0
                print(
                    f"[{i}/{len(files)}] {rel}  "
                    f"{before/1e9:.2f}→{after/1e9:.2f} GB  saved {saved_pct:.1f}%  ({dt:.1f}s)"
                )
            elif status == "skipped":
                skipped += 1
                print(f"[{i}/{len(files)}] {rel}  SKIP already compressed")
            else:
                failed.append(rel)
                print(f"[{i}/{len(files)}] {rel}  ERROR {err}  ({dt:.1f}s)")

    t_total = time.perf_counter() - t_start
    print(f"\nWall time: {t_total:.1f}s")
    print(f"Done: {done}/{len(files)}; skipped {skipped}")
    if total_before:
        saved_pct = (1 - total_after / total_before) * 100
        print(
            f"Total: {total_before/1e9:.2f} GB → {total_after/1e9:.2f} GB  "
            f"(saved {saved_pct:.1f}%, throughput {total_before/1e9/t_total:.2f} GB/s in)"
        )
    if failed:
        print(f"Failed: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
