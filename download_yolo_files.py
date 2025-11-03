import os
import sys
import time
import math
from urllib import request, error


FILES = [
    {
        "name": "yolov3-tiny.weights",
        "url": "https://pjreddie.com/media/files/yolov3-tiny.weights",
        "expected_mb": 33.7,
    },
    {
        "name": "yolov3-tiny.cfg",
        "url": "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg",
        "expected_mb": 0.001,  # ~1 KB
    },
    {
        "name": "coco.names",
        "url": "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
        "expected_mb": 0.001,  # ~1 KB
    },
]


def human_size(num_bytes):
    if num_bytes is None:
        return "unknown size"
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    size = float(num_bytes)
    while size >= 1024 and i < len(units) - 1:
        size /= 1024.0
        i += 1
    return f"{size:.1f} {units[i]}"


def get_remote_size(url):
    try:
        req = request.Request(url, method="HEAD")
        with request.urlopen(req, timeout=30) as resp:
            length = resp.headers.get("Content-Length")
            return int(length) if length else None
    except Exception:
        # Fallback: try GET but only read headers
        try:
            with request.urlopen(url, timeout=30) as resp:
                length = resp.headers.get("Content-Length")
                return int(length) if length else None
        except Exception:
            return None


def download_with_progress(url, dest, total_size):
    """Download a URL to dest, showing tqdm if available, else percentage."""
    chunk_size = 1024 * 64
    bytes_read = 0

    # Try tqdm
    try:
        from tqdm import tqdm  # type: ignore

        bar_total = total_size if total_size is not None else 0
        desc = os.path.basename(dest)
        with request.urlopen(url, timeout=60) as resp, open(dest, "wb") as f, tqdm(
            total=bar_total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=desc,
            disable=(total_size is None),
        ) as pbar:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                bytes_read += len(chunk)
                if total_size is not None:
                    pbar.update(len(chunk))
        return bytes_read
    except Exception:
        # Fallback to manual progress without tqdm
        pass

    # Without tqdm
    last_percent = -1
    start_time = time.time()
    with request.urlopen(url, timeout=60) as resp, open(dest, "wb") as f:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            bytes_read += len(chunk)
            if total_size:
                percent = int(bytes_read * 100 / total_size)
                if percent != last_percent:
                    elapsed = max(time.time() - start_time, 1e-6)
                    speed = bytes_read / elapsed  # B/s
                    sys.stdout.write(
                        f"\rDownloading {os.path.basename(dest)}: {percent}% ({human_size(bytes_read)}/{human_size(total_size)}) at {human_size(speed)}/s"
                    )
                    sys.stdout.flush()
                    last_percent = percent
        if total_size:
            sys.stdout.write("\n")
    return bytes_read


def should_redownload(path):
    if not os.path.exists(path):
        return True
    while True:
        ans = input(f"File '{path}' already exists. Re-download? [y/N]: ").strip().lower()
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no", ""):
            return False
        print("Please answer 'y' or 'n'.")


def verify_size(path, remote_size, expected_mb):
    try:
        local_size = os.path.getsize(path)
    except OSError:
        return False, f"local file not found after download"

    # Verify against server-declared size if available
    if remote_size is not None and local_size != remote_size:
        return False, f"size mismatch (got {human_size(local_size)}, expected {human_size(remote_size)})"

    # Verify against expected size from spec with tolerance
    expected_bytes = int(expected_mb * 1024 * 1024)
    tolerance = max(2048, int(expected_bytes * 0.20))  # allow 20% or 2KB, whichever larger
    if abs(local_size - expected_bytes) > tolerance:
        return False, f"unexpected size (got {human_size(local_size)}, around {expected_mb:.1f} MB expected)"

    return True, None


def download_file(item, attempts=3):
    name = item["name"]
    url = item["url"]
    expected_mb = item["expected_mb"]
    dest = os.path.join(os.getcwd(), name)

    if not should_redownload(dest):
        print(f"✓ Skipped (already exists): {name}")
        return True

    remote_size = get_remote_size(url)
    size_text = human_size(remote_size) if remote_size else f"~{expected_mb:.1f} MB"
    print(f"Downloading {name}: {size_text}")

    for attempt in range(1, attempts + 1):
        try:
            tmp_dest = dest + ".part"
            if os.path.exists(tmp_dest):
                try:
                    os.remove(tmp_dest)
                except OSError:
                    pass

            bytes_downloaded = download_with_progress(url, tmp_dest, remote_size)

            # Move into place
            if os.path.exists(dest):
                try:
                    os.remove(dest)
                except OSError:
                    pass
            os.replace(tmp_dest, dest)

            ok, reason = verify_size(dest, remote_size, expected_mb)
            if ok:
                print(f"✓ Successfully downloaded {name}")
                return True
            else:
                print(f"✗ Failed to download {name}: {reason}")
                # If verification failed and attempts remain, retry
                if attempt < attempts:
                    print(f"Retrying ({attempt}/{attempts})...")
                    continue
                return False
        except (error.URLError, error.HTTPError, TimeoutError) as e:
            print(f"✗ Network error while downloading {name}: {e}")
            if attempt < attempts:
                print(f"Retrying ({attempt}/{attempts})...")
                time.sleep(2 * attempt)
                continue
            return False
        except KeyboardInterrupt:
            print("\nDownload interrupted by user.")
            return False
        except Exception as e:
            print(f"✗ Failed to download {name}: {e}")
            if attempt < attempts:
                print(f"Retrying ({attempt}/{attempts})...")
                time.sleep(2 * attempt)
                continue
            return False

    return False


def main():
    print("Downloading YOLO model files for object detection...")
    all_ok = True
    for item in FILES:
        ok = download_file(item)
        all_ok = all_ok and ok

    if all_ok:
        print("All YOLO files downloaded successfully!")
    else:
        print("Some files failed to download. Please check the errors above.")


if __name__ == "__main__":
    main()


