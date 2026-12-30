// Bluebon entrypoint. SURGE builds the TensorRT engine from Models/model.onnx.
#include <NvInferRuntime.h>
#include <cuda_runtime_api.h>
#include <gdal.h>
#include <ogr_srs_api.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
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

void segment(GDALDatasetH src, GDALDatasetH dst, Predictor& predict) {
    const int width = GDALGetRasterXSize(src), height = GDALGetRasterYSize(src);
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
                auto band = GDALGetRasterBand(src, c + 1);
                float* values = data.data() + c * plane;
                check(GDALRasterIO(band, GF_Read, x, y, w, h, values, w, h, GDT_Float32,
                                   sizeof(float), tile * sizeof(float)) == CE_None, "Tile read failed");
                int defined = 0;
                const float nodata = GDALGetRasterNoDataValue(band, &defined);
                for (int i = 0; i < plane; ++i)
                    if (!std::isfinite(values[i]) || (defined && values[i] == nodata)) values[i] = 0;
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
        check(GDALRasterIO(GDALGetRasterBand(dst, 1), GF_Write, 0, y, width, rows,
                           mask.data(), width, rows, GDT_Byte, 0, 0) == CE_None, "Mask write failed");
        if (last) break;
        // Only the overlap can receive more votes from the next strip.
        std::copy(scores.begin() + stride * rowSize, scores.end(), scores.begin());
        std::fill(scores.begin() + overlap * rowSize, scores.end(), 0.f);
    }
}

fs::path findEngine() {
    if (const char* path = std::getenv("SURGE_ENGINE_PATH")) return path;
    fs::path engine;
    for (auto folder : {"Runtime", "Models"}) {
        if (!fs::is_directory(folder)) continue;
        for (const auto& file : fs::recursive_directory_iterator(folder)) {
            const auto ext = file.path().extension();
            if (file.is_regular_file() && (ext == ".engine" || ext == ".plan" || ext == ".trt")) {
                check(engine.empty(), "Multiple engines found. Set SURGE_ENGINE_PATH.");
                engine = file.path();
            }
        }
    }
    check(!engine.empty(), "Provide --engine or place a TensorRT engine under Runtime/ or Models/");
    return engine;
}

int main(int argc, char** argv) {
    try {
        fs::path input, output, engine;
        for (int i = 1; i < argc; i += 2) {
            check(i + 1 < argc, "Expected a value after the argument");
            const std::string key(argv[i]);
            if (key == "--input") input = argv[i + 1];
            else if (key == "--output") output = argv[i + 1];
            else if (key == "--engine") engine = argv[i + 1];
            else throw std::runtime_error("Unknown argument: " + key);
        }
        check(!input.empty() && !output.empty(), "Usage: main --input scene.tif --output scene_mask.tif");
        check(!fs::exists(output), "Output already exists");
        GDALAllRegister();
        using Dataset = std::unique_ptr<void, decltype(&GDALClose)>;
        Dataset src(GDALOpen(input.c_str(), GA_ReadOnly), GDALClose);
        check(src && GDALGetRasterCount(src.get()) == 4, "Expected a red, green, blue, NIR TIFF");
        double transform[6];
        bool mapped = GDALGetGeoTransform(src.get(), transform) == CE_None;
        auto srs = GDALGetSpatialRef(src.get());
        if (mapped && srs && OSRIsProjected(srs)) {
            const double unit = OSRGetLinearUnits(srs, nullptr);
            check(std::abs(std::hypot(transform[1], transform[4]) * unit - 4.8) <= .01 &&
                  std::abs(std::hypot(transform[2], transform[5]) * unit - 4.8) <= .01,
                  "Expected 4.8 m input pixels");
        }
        Predictor predict(engine.empty() ? findEngine() : engine);
        if (output.has_parent_path()) fs::create_directories(output.parent_path());
        Dataset dst(GDALCreate(GDALGetDriverByName("GTiff"), output.c_str(),
                               GDALGetRasterXSize(src.get()), GDALGetRasterYSize(src.get()),
                               1, GDT_Byte, nullptr), GDALClose);
        check(bool(dst), "Cannot create output");
        try {
            if (mapped) check(GDALSetGeoTransform(dst.get(), transform) == CE_None, "Invalid transform");
            if (srs) check(GDALSetSpatialRef(dst.get(), srs) == CE_None, "Invalid CRS");
            segment(src.get(), dst.get(), predict);
            dst.reset();
            check(CPLGetLastErrorType() < CE_Failure, "Failed to finalize mask");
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
