// The pinhole faces of a panorama as bytes, for trainers that read one view at a time.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

struct PanoramaFace {
    int image = 0;                      // which panorama
    int source_width = 0, source_height = 0;
    int width = 0, height = 0;
    std::array<float, 4> intrins{};     // fx, fy, cx, cy in face pixels
    std::array<float, 9> axes{};        // the face's frame in the panorama's
};

// Samples a face where the GT warp (kernels/pixelwise/ImageWarp.cu) does. Decoded
// panoramas stay until `keep` others were read more recently. With `masked` the pixels
// of both are followed by a byte each, 0 where there is no photo. Thread safe.
class PanoramaFaces {
public:
    using ReadImage = std::function<void(int image, uint8_t* pixels)>;
    PanoramaFaces(ReadImage read, size_t keep, bool masked);

    void read(const PanoramaFace& face, uint8_t* pixels);

private:
    using Pixels = std::shared_ptr<const std::vector<uint8_t>>;
    struct Sample { float x, y; };
    using Samples = std::shared_ptr<const std::vector<Sample>>;
    using FaceKey = std::array<float, 17>;

    Pixels panorama(const PanoramaFace& face);
    Samples samples(const PanoramaFace& face);

    const ReadImage read_image;
    const size_t keep;
    const bool masked;
    std::mutex mutex;
    std::list<int> recent;              // newest first
    struct Entry { std::shared_future<Pixels> pixels; std::list<int>::iterator age; };
    std::map<int, Entry> decoded;
    std::map<FaceKey, std::shared_future<Samples>> maps;
};
