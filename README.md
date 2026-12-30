# OmniCloudBluebon

Run OmniCloudMask on a four-band 4.8 m TIFF and produce one cloud and shadow mask at the input dimensions. Use this directory as the **repository root**. The package includes the ONNX weights, the C++ entrypoint for SURGE and a Python runner for local testing.

## SURGE submission

| Field | Value |
| --- | --- |
| Model name | OmniCloudBluebon |
| Description | Maps clear sky, thick cloud, thin cloud and cloud shadow in 4.8 m RGB+NIR imagery. Produces a single-band, four-class mask aligned with the input image for cloud screening. |
| Mission | Bluebon, Orin NX 16 GB, 4.8 m, RGB+NIR |
| Model type / format / visibility | Deep learning / ONNX / Private |
| Repository URL | `https://github.com/OWNER/REPO` |
| Repository authentication key | Enter a repository read key directly in SURGE. |
| Model file URL | `https://github.com/OWNER/REPO/blob/main/Models/model.onnx` |
| Cache repository source | Optional. Leave unchecked for the first validation. |
| Sensor preset | RGB-NIR @ 4.8 m, C++/CUDA |
| Input order | red → green → blue → nir |
| Processing level | L1B, assuming radiometrically corrected imagery |
| Data masks | Leave all unchecked. |
| Validation sample | Load repository samples and select `bluebon.tif`. |
| Output | Multiclass segmentation, suffix `mask`, one band, four classes, 8-bit if requested |
| Class IDs | 0 Clear, 1 Thick cloud, 2 Thin cloud, 3 Cloud shadow |

Replace OWNER and REPO with the actual GitHub owner and repository after pushing. If you use a different branch, replace main in the model URL.

Add two **Predefined path** arguments. Enter the names without leading dashes. Configure the output first if its binding is unavailable.

| Name | Binding |
| --- | --- |
| `input` | Input image |
| `output` | Output image for suffix `mask` |

No numeric arguments or auxiliary masks are needed. The executable uses the output path supplied by SURGE.

The [submission guide](http://localhost:5000/docs/submission/) and [mission guide](http://localhost:5000/developer/missions/blubon) describe the layout and metadata. The precise JSON field names, engine handoff and native link libraries require confirmation through SURGE validation. The included model_specs.json describes the packaged tensors and preprocessing.

## Local execution

Use Python 3.10+ in a virtual environment from the repository root.

```sh
python -m pip install -r requirements.txt
python run.py --input SampleData/Input/bluebon.tif --output Runtime/bluebon_mask.tif
```

Choose a new output path for each run. The checked-in [reference mask](SampleData/Output/bluebon_mask.tif) was generated with ONNX Runtime on CPU. The input is a synthetic 512 × 480 RGB+NIR TIFF at 4.8 m with no geographic location. It exercises overlap, edge padding and missing values. The reference records model predictions for checking execution. Assess accuracy with labeled mission imagery.

## Input and output

Supply a co-registered TIFF with exactly four finite bands in red, green, blue, near-infrared order. Use radiometric values or reflectance, with zero for missing data. Band four must carry NIR. For projected data the runners check for 4.8 m pixels within 0.01 m. For an image without a projected CRS, supply pixels already sampled at 4.8 m. The output preserves the input pixel grid and available affine georeferencing.

The model is a local FP16 RegNetY v4 export of [OmniCloudMask](https://github.com/DPIRD-DMA/OmniCloudMask) with an added ONNX input adapter. It accepts all four channels. The original network uses red, green and NIR. The adapter ignores blue and standardizes each selected band independently over nonzero pixels. Pass raw values only once. This adaptation uses the original weights at native 4.8 m. The upstream [resolution guide](https://omnicloudmask.readthedocs.io/en/latest/resolution.html) gives 5 m as the fine end of the supported range for recent models. Accuracy on Bluebon imagery has yet to be measured.

| ONNX tensor | Type | NCHW dimensions | Contents |
| --- | --- | --- | --- |
| `rgb_nir` | float32 | 1 × 4 × 256 × 256 | Raw red, green, blue, NIR |
| `logits` | float32 | 1 × 4 × 256 × 256 | Scores in class ID order |

Both runners use 256-pixel tiles, a stride of 205 and zero padding on the right and bottom. A separable Hann window blends overlapping scores before argmax. The result is a single-band uint8 TIFF. Pixels missing all three predictive bands receive 0, so use the original validity footprint to exclude them when computing cloud statistics.

## Native execution

SURGE manages the build and engine generation. The entrypoint targets Linux with C++17, GDAL, CUDA and TensorRT 8.6+ with named I/O. It expects a serialized engine built on the target device with float32 linear I/O. For a standalone test with the SDK and trtexec installed, run from this directory.

```sh
g++ -std=c++17 -O2 main.cpp $(gdal-config --cflags) -I/usr/local/cuda/include -L/usr/local/cuda/lib64 $(gdal-config --libs) -lnvinfer -lcudart -o Runtime/omnicloud
trtexec --onnx=Models/model.onnx --fp16 --saveEngine=Runtime/model.engine
Runtime/omnicloud --input SampleData/Input/bluebon.tif --output Runtime/native_mask.tif
```

The executable accepts an explicit local `--engine` path, then checks the optional `SURGE_ENGINE_PATH` environment variable, then looks for one .engine, .plan or .trt file under Runtime/ and Models/. Only the ONNX model belongs in Git. GPU precision and compiler choices can shift predictions near class boundaries.

## Attribution

OmniCloudMask by DPIRD-DMA. See [upstream license](LICENSE-OmniCloudMask.txt). Model source in the original workspace was the 256-pixel FP16 export of the v4 checkpoint. The packaged model includes its weights in one file.
