// Bluebon entrypoint. SURGE builds the TensorRT engine from Models/model.onnx.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <tiffio.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace nvinfer1;
constexpr int tile = 256, overlap = 51, stride = tile - overlap;
constexpr int plane = tile * tile;
constexpr size_t bytes = 4 * plane * sizeof(float);

void check(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

void gpu(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

struct Logger : ILogger {
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) std::cerr << msg << '\n';
    }
};

struct Buffer {
    void* data = nullptr;
    Buffer() { gpu(cudaMalloc(&data, bytes)); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

class Predictor {
    Logger logger;
    std::unique_ptr<IRuntime> runtime{createInferRuntime(logger)};
    std::unique_ptr<ICudaEngine> engine;
    std::unique_ptr<IExecutionContext> context;
    Buffer input, output;
    cudaStream_t stream{};

    void bind(const char* name, TensorIOMode mode, void* buffer) {
        const auto dims = engine->getTensorShape(name);
        check(engine->getTensorIOMode(name) == mode &&
              engine->getTensorDataType(name) == DataType::kFLOAT &&
              engine->getTensorFormat(name) == TensorFormat::kLINEAR &&
              dims.nbDims == 4 && dims.d[0] == 1 && dims.d[1] == 4 &&
              dims.d[2] == tile && dims.d[3] == tile &&
              context->setTensorAddress(name, buffer), std::string("Invalid binding: ") + name);
    }

public:
    explicit Predictor(const fs::path& path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        check(runtime && file && file.tellg() > 0, "Cannot load engine: " + path.string());
        std::vector<char> plan(static_cast<size_t>(file.tellg()));
        file.seekg(0);
        check(bool(file.read(plan.data(), plan.size())), "Incomplete engine");
        engine.reset(runtime->deserializeCudaEngine(plan.data(), plan.size()));
        check(engine && engine->getNbIOTensors() == 2, "Invalid engine");
        context.reset(engine->createExecutionContext());
        check(bool(context), "Cannot create TensorRT context");
        bind("rgb_nir", TensorIOMode::kINPUT, input.data);
        bind("logits", TensorIOMode::kOUTPUT, output.data);
        gpu(cudaStreamCreate(&stream));
    }

    ~Predictor() { cudaStreamDestroy(stream); }

    void run(const float* pixels, float* logits) {
        gpu(cudaMemcpyAsync(input.data, pixels, bytes, cudaMemcpyHostToDevice, stream));
        check(context->enqueueV3(stream), "TensorRT inference failed");
        gpu(cudaMemcpyAsync(logits, output.data, bytes, cudaMemcpyDeviceToHost, stream));
        gpu(cudaStreamSynchronize(stream));
    }
};

using Tiff = std::unique_ptr<TIFF, decltype(&TIFFClose)>;

// Read raw samples without interpreting band four as an alpha channel.
struct Image {
    int width, height;
    std::vector<uint16_t> samples;

    explicit Image(const fs::path& path) {
        Tiff src(TIFFOpen(path.c_str(), "r"), TIFFClose);
        check(bool(src), "Cannot open input TIFF");
        uint32_t w = 0, h = 0;
        uint16_t bands = 0, bits = 0, format = 0, layout = 0, orientation = 0;
        TIFFGetField(src.get(), TIFFTAG_IMAGEWIDTH, &w);
        TIFFGetField(src.get(), TIFFTAG_IMAGELENGTH, &h);
        TIFFGetFieldDefaulted(src.get(), TIFFTAG_SAMPLESPERPIXEL, &bands);
        TIFFGetFieldDefaulted(src.get(), TIFFTAG_BITSPERSAMPLE, &bits);
        TIFFGetFieldDefaulted(src.get(), TIFFTAG_SAMPLEFORMAT, &format);
        TIFFGetFieldDefaulted(src.get(), TIFFTAG_PLANARCONFIG, &layout);
        TIFFGetFieldDefaulted(src.get(), TIFFTAG_ORIENTATION, &orientation);
        check(w && h && w <= INT32_MAX && h <= INT32_MAX && bands == 4 &&
              format == SAMPLEFORMAT_UINT && (bits == 8 || bits == 16) &&
              orientation == ORIENTATION_TOPLEFT, "Expected a top-left uint8 or uint16 RGB+NIR TIFF");
        width = int(w);
        height = int(h);
        samples.resize(size_t(w) * h * 4);
        const bool separate = layout == PLANARCONFIG_SEPARATE;
        const bool tiled = TIFFIsTiled(src.get());
        uint32_t blockWidth = w, blockHeight = 1;
        if (tiled) {
            TIFFGetField(src.get(), TIFFTAG_TILEWIDTH, &blockWidth);
            TIFFGetField(src.get(), TIFFTAG_TILELENGTH, &blockHeight);
        }
        const auto blockBytes = tiled ? TIFFTileSize(src.get()) : TIFFScanlineSize(src.get());
        check(blockBytes > 0 && blockWidth && blockHeight, "Invalid TIFF block");
        std::vector<uint16_t> block((blockBytes + 1) / 2);
        const int channels = separate ? 1 : 4;
        for (int band = 0; band < 4; band += channels) {
            for (uint32_t y = 0; y < h; y += blockHeight) {
                for (uint32_t x = 0; x < w; x += blockWidth) {
                    if (tiled) {
                        check(TIFFReadTile(src.get(), block.data(), x, y, 0, band) == blockBytes,
                              "Cannot read TIFF tile");
                    } else {
                        check(TIFFReadScanline(src.get(), block.data(), y, band) == 1,
                              "Cannot read TIFF row");
                    }
                    for (uint32_t j = 0; j < std::min(blockHeight, h - y); ++j) {
                        for (uint32_t i = 0; i < std::min(blockWidth, w - x); ++i) {
                            const size_t pos = (size_t(j) * blockWidth + i) * channels;
                            const size_t pixel = size_t(y + j) * w + x + i;
                            for (int c = 0; c < channels; ++c) {
                                samples[size_t(band + c) * w * h + pixel] = bits == 16
                                    ? block[pos + c] : reinterpret_cast<const uint8_t*>(block.data())[pos + c];
                            }
                        }
                    }
                }
            }
        }
    }
};

void configureMask(TIFF* dst, int width, int height) {
    check(TIFFSetField(dst, TIFFTAG_IMAGEWIDTH, width) &&
          TIFFSetField(dst, TIFFTAG_IMAGELENGTH, height) &&
          TIFFSetField(dst, TIFFTAG_SAMPLESPERPIXEL, 1) &&
          TIFFSetField(dst, TIFFTAG_BITSPERSAMPLE, 8) &&
          TIFFSetField(dst, TIFFTAG_COMPRESSION, COMPRESSION_NONE) &&
          TIFFSetField(dst, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) &&
          TIFFSetField(dst, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) &&
          TIFFSetField(dst, TIFFTAG_ROWSPERSTRIP, 32), "Cannot set mask tags");
}

template<class Inference>
void segment(const Image& src, TIFF* dst, Inference& predict) {
    const int width = src.width, height = src.height;
    const size_t rowSize = size_t(width) * 4;
    std::vector<float> data(4 * plane), logits(4 * plane), scores(tile * rowSize);
    std::vector<unsigned char> mask(size_t(tile) * width);
    float hann[tile];
    for (int i = 0; i < tile; ++i)
        hann[i] = 0.5 - 0.5 * std::cos(2.0 * std::acos(-1.0) * (i + 1) / (tile + 1));

    for (int y = 0; y < height; y += stride) {
        const int h = std::min(tile, height - y);
        for (int x = 0; x < width; x += stride) {
            const int w = std::min(tile, width - x);
            std::fill(data.begin(), data.end(), 0.f);
            for (int c = 0; c < 4; ++c) {
                for (int j = 0; j < h; ++j) {
                    const size_t offset = (size_t(c) * height + y + j) * width + x;
                    std::copy_n(src.samples.data() + offset, w, data.data() + c * plane + j * tile);
                }
            }
            predict.run(data.data(), logits.data());
            for (int j = 0; j < h; ++j) {
                for (int i = 0; i < w; ++i) {
                    const int p = j * tile + i;
                    if (!data[p] && !data[plane + p] && !data[3 * plane + p]) continue;
                    const float weight = hann[j] * hann[i];
                    const size_t offset = (size_t(j) * width + x + i) * 4;
                    for (int c = 0; c < 4; ++c) {
                        const float score = logits[c * plane + p];
                        check(std::isfinite(score), "Non-finite logits");
                        scores[offset + c] += weight * score;
                    }
                }
            }
            if (w == width - x) break;
        }

        const bool last = h == height - y;
        const int rows = last ? h : stride;
        for (size_t p = 0; p < size_t(rows) * width; ++p) {
            const auto first = scores.data() + 4 * p;
            mask[p] = static_cast<unsigned char>(std::max_element(first, first + 4) - first);
        }
        for (int j = 0; j < rows; ++j)
            check(TIFFWriteScanline(dst, mask.data() + size_t(j) * width, y + j, 0) == 1,
                  "Mask write failed");
        if (last) break;
        // Only the overlap can receive more votes from the next strip.
        std::copy(scores.begin() + stride * rowSize, scores.end(), scores.begin());
        std::fill(scores.begin() + overlap * rowSize, scores.end(), 0.f);
    }
}

int main(int argc, char** argv) {
    try {
        fs::path input, output, engine = "Models/model.engine";
        for (int i = 1; i < argc; i += 2) {
            check(i + 1 < argc, "Expected a value after the argument");
            const std::string key(argv[i]);
            if (key == "--input") input = argv[i + 1];
            else if (key == "--output") output = argv[i + 1];
            else if (key == "--engine") engine = argv[i + 1];
            else throw std::runtime_error("Unknown argument: " + key);
        }
        check(!input.empty() && !output.empty(), "Usage: main --input scene.tif --output scene-mask.tif");
        check(!fs::exists(output), "Output already exists");
        Image src(input);
        Predictor predict(engine);
        if (output.has_parent_path()) fs::create_directories(output.parent_path());
        Tiff dst(TIFFOpen(output.c_str(), "wl"), TIFFClose);
        check(bool(dst), "Cannot create output");
        try {
            configureMask(dst.get(), src.width, src.height);
            segment(src, dst.get(), predict);
            check(TIFFWriteDirectory(dst.get()) == 1, "Failed to finalize mask");
        } catch (...) {
            dst.reset();
            fs::remove(output);
            throw;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
