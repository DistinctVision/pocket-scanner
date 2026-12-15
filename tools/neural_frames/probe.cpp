// CPU probe for the pinned exports. Input and output are little-endian float32.
#include <onnxruntime_cxx_api.h>
#include <sys/resource.h>

#include <chrono>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Clock = std::chrono::steady_clock;

static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static long peakKiB() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss;
}

template <typename T>
static Ort::Value tensor(std::vector<T>& data, std::initializer_list<int64_t> shape) {
    auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    return Ort::Value::CreateTensor<T>(cpu, data.data(), data.size(), shape.begin(), shape.size());
}

static void save(const std::string& path, const Ort::Value& value, size_t count) {
    auto info = value.GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || info.GetElementCount() != count)
        throw std::runtime_error("Unexpected output: " + path);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(value.GetTensorData<float>()), count * sizeof(float));
    out.close();
    if (!out) throw std::runtime_error("Cannot write " + path);
}

static void run(const std::string& model, int frames) {
    const bool sam = model == "sam3";
    const bool metric = model == "metric";
    if (!sam && !metric && model != "small") throw std::runtime_error("Unknown model");
    const int side = sam ? 1008 : metric ? 504 : 392;
    const auto start = Clock::now();
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "pocket");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(2);
    options.SetInterOpNumThreads(1);
    options.DisableCpuMemArena();
    options.DisableMemPattern();
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
    options.AddConfigEntry("session.disable_prepacking", "1");
    const char* path = sam ? "sam3.onnx" : metric ? "metric.onnx" : "DA3-SMALL-392.onnx";
    Ort::Session encoder(env, path, options);
    Ort::Session decoder(nullptr);
    if (sam) decoder = Ort::Session(env, "prompt_encoder_mask_decoder.onnx", options);
    const double load = elapsed(start);
    std::vector<float> pixels(3 * side * side);
    const char* input = sam ? "pixel_values" : "image";
    const char* depth[] = {"depth", "sky"};
    const char* embeddings[] = {"image_embeddings.0", "image_embeddings.1", "image_embeddings.2"};
    for (int i = 0; i < frames; ++i) {
        const auto prefix = std::to_string(i) + ".";
        std::ifstream file(prefix + "input", std::ios::binary);
        file.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
        std::vector<float> point(2);
        if (sam) file.read(reinterpret_cast<char*>(point.data()), 2 * sizeof(float));
        if (!file || file.peek() != EOF) throw std::runtime_error("Invalid input " + prefix);
        auto image = tensor(pixels, {1, 3, side, side});
        const auto begin = Clock::now();
        auto result = encoder.Run(Ort::RunOptions{}, &input, &image, 1, sam ? embeddings : depth,
                                  sam      ? 3
                                  : metric ? 2
                                           : 1);
        const double encode = elapsed(begin);
        double decode = 0;
        if (sam) {
            std::vector<int64_t> label{1};
            std::vector<float> boxes;
            const char* names[] = {"input_points", "input_labels", "input_boxes",
                                   embeddings[0],  embeddings[1],  embeddings[2]};
            Ort::Value inputs[] = {tensor(point, {1, 1, 1, 2}), tensor(label, {1, 1, 1}),
                                   tensor(boxes, {1, 0, 4}),    std::move(result[0]),
                                   std::move(result[1]),        std::move(result[2])};
            const char* outputs[] = {"iou_scores", "pred_masks", "object_score_logits"};
            const auto prompt = Clock::now();
            auto masks = decoder.Run(Ort::RunOptions{}, names, inputs, 6, outputs, 3);
            decode = elapsed(prompt);
            save(prefix + "scores", masks[0], 3);
            save(prefix + "masks", masks[1], 3 * 288 * 288);
            save(prefix + "object", masks[2], 1);
        } else {
            save(prefix + "depth", result[0], side * side);
            if (metric) save(prefix + "sky", result[1], side * side);
        }
        std::cout << "{\"load_ms\":" << load << ",\"inference_ms\":" << encode + decode
                  << ",\"decoder_ms\":" << decode << ",\"peak_kib\":" << peakKiB() << "}" << std::endl;
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Expected MODEL FRAME_COUNT");
        run(argv[1], std::stoi(argv[2]));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
