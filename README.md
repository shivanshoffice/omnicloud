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

Keep the portal suffix as `mask`. SURGE adds the hyphen. The version 1 manifest declares `output_suffix` as `-mask` and `output_extension` as `tif`. The reference file for `bluebon.tif` must be named `bluebon-mask.tif`. Keep the model name and class labels in the portal.

## Local execution

Use Python 3.10+ in a virtual environment from the repository root.

```sh
python -m pip install -r requirements.txt
python run.py --input SampleData/Input/bluebon.tif --output Runtime/bluebon-mask.tif
```

Choose a new output path for each run. The [reference mask](SampleData/Output/bluebon-mask.tif) was written by the native TIFF writer using ONNX Runtime CPU predictions. The synthetic 256 × 256 sample includes clear and cloudy patches with missing pixels. It checks the inference and encoding path. GPU kernels can affect class decisions near ties. Assess accuracy separately on labeled mission imagery.

## Input and output

Use a top-left TIFF with four co-registered bands in red, green, blue, NIR order. The submission declares uint16 sensor samples at 4.8 m. The native reader also accepts uint8, planar or interleaved, tiled or stripped. Use zero for missing samples. Supply imagery already on the 4.8 m grid. The mission runner writes a pixel-aligned mask without geographic tags. The Python runner retains available affine georeferencing and checks projected pixel spacing.

The model is a local FP16 RegNetY v4 export of [OmniCloudMask](https://github.com/DPIRD-DMA/OmniCloudMask) with an added ONNX input adapter. It accepts all four channels. The original network uses red, green and NIR. The adapter ignores blue and standardizes each selected band independently over nonzero pixels. Pass raw values only once. This adaptation uses the original weights at native 4.8 m. The upstream [resolution guide](https://omnicloudmask.readthedocs.io/en/latest/resolution.html) gives 5 m as the fine end of the supported range for recent models. Accuracy on Bluebon imagery has yet to be measured.

| ONNX tensor | Type | NCHW dimensions | Contents |
| --- | --- | --- | --- |
| `rgb_nir` | float32 | 1 × 4 × 256 × 256 | Raw red, green, blue, NIR |
| `logits` | float32 | 1 × 4 × 256 × 256 | Scores in class ID order |

Both runners use 256-pixel tiles, a stride of 205 and zero padding on the right and bottom. A separable Hann window blends overlapping scores before argmax. The result is a single-band uint8 TIFF. Pixels missing all three predictive bands receive 0, so use the original validity footprint to exclude them when computing cloud statistics.

## Native execution

SURGE builds main.cpp as C++17 with CUDA, TensorRT and libtiff. It generates `Models/model.engine` for the target Orin. The runner uses TensorRT 8.5 or newer with named, linear FP32 input and output tensors. For a standalone build on the target device, run these commands from the repository root.

```sh
g++ -std=c++17 -O2 main.cpp -I/usr/local/cuda/include -L/usr/local/cuda/lib64 -ltiff -lnvinfer -lcudart -o Runtime/omnicloud
/usr/src/tensorrt/bin/trtexec --onnx=Models/model.onnx --fp16 --saveEngine=Models/model.engine
Runtime/omnicloud --input SampleData/Input/bluebon.tif --output Runtime/bluebon-mask.tif
```

Use `--engine` only for a standalone run with an alternate engine path. The packaged model loads the SURGE-generated engine by default. Keep generated engines and local outputs out of the submission.

## Attribution

OmniCloudMask by DPIRD-DMA. See [upstream license](LICENSE-OmniCloudMask.txt). Model source in the original workspace was the 256-pixel FP16 export of the v4 checkpoint. The packaged model includes its weights in one file.
