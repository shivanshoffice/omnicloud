"""Run the packaged Bluebon ONNX model locally with ONNX Runtime."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import rasterio
from rasterio.windows import Window

MODEL = Path(__file__).resolve().parent / "Models" / "model.onnx"
SIZE = 256
OVERLAP = 51
STRIDE = SIZE - OVERLAP


def predict(source, output, session):
    if source.count != 4:
        raise ValueError("Provide four bands in red, green, blue, NIR order.")
    if source.crs and source.crs.is_projected:
        meters = np.array(source.res) * source.crs.linear_units_factor[1]
        if not np.allclose(meters, 4.8, atol=0.01, rtol=0):
            raise ValueError(f"Expected 4.8 m pixels, got {meters} m. Resample before inference.")

    hann = np.hanning(SIZE + 2)[1:-1].astype(np.float32)
    weights = hann[:, None] * hann[None, :]
    width, height = source.width, source.height
    scores = np.zeros((4, SIZE, width), np.float32)
    rows = range(0, max(1, height - OVERLAP), STRIDE)
    for y in rows:
        h = min(SIZE, height - y)
        for x in range(0, max(1, width - OVERLAP), STRIDE):
            w = min(SIZE, width - x)
            data = source.read(window=Window(x, y, w, h), out_dtype="float32")
            for i, band in enumerate(data, start=1):
                nodata = source.nodatavals[i - 1]
                if nodata is not None:
                    band[band == nodata] = 0
            data[~np.isfinite(data)] = 0
            valid = np.any(data[[0, 1, 3]] != 0, axis=0)
            if not valid.any():
                continue
            tile = np.zeros((1, 4, SIZE, SIZE), np.float32)
            tile[0, :, :h, :w] = data
            logits = session.run(["logits"], {"rgb_nir": tile})[0][0, :, :h, :w]
            if not np.isfinite(logits).all():
                raise ValueError(f"Non-finite logits at x={x}, y={y}")
            scores[:, :h, x:x + w] += logits * (weights[:h, :w] * valid)

        # Once these rows have all their votes, reuse their memory for the next strip.
        last = y == rows[-1]
        count = h if last else STRIDE
        mask = scores[:, :count].argmax(axis=0).astype(np.uint8)
        output.write(mask, 1, window=Window(0, y, width, count))
        if not last:
            scores[:, :OVERLAP] = scores[:, STRIDE:]
            scores[:, OVERLAP:] = 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a separate output file.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.input) as src:
        profile = dict(driver="GTiff", width=src.width, height=src.height, count=1,
                       dtype="uint8", compress="deflate", BIGTIFF="IF_SAFER")
        if src.crs or not src.transform.is_identity:
            profile.update(crs=src.crs, transform=src.transform)
        try:
            with rasterio.open(args.output, "w", **profile) as dst:
                predict(src, dst, session)
        except Exception:
            args.output.unlink(missing_ok=True)
            raise


if __name__ == "__main__":
    main()
