#include "engine/PanoramaFaces.h"

#include <algorithm>
#include <cmath>

PanoramaFaces::PanoramaFaces(ReadImage read, size_t keep_count, bool with_mask)
    : read_image(std::move(read)), keep(std::max<size_t>(1, keep_count)), masked(with_mask) {}

PanoramaFaces::Pixels PanoramaFaces::panorama(const PanoramaFace& face) {
    std::promise<Pixels> promise;
    std::shared_future<Pixels> pixels;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = decoded.find(face.image);
        if (it != decoded.end()) {
            recent.splice(recent.begin(), recent, it->second.age);
            pixels = it->second.pixels;
        } else {
            recent.push_front(face.image);
            decoded[face.image] = {promise.get_future().share(), recent.begin()};
            while (recent.size() > keep) {
                decoded.erase(recent.back());
                recent.pop_back();
            }
        }
    }
    if (pixels.valid()) return pixels.get();
    try {
        auto data = std::make_shared<std::vector<uint8_t>>(
            size_t(face.source_width) * face.source_height * (3 + masked));
        read_image(face.image, data->data());
        promise.set_value(data);
        return data;
    } catch (...) {
        promise.set_exception(std::current_exception());
        throw;
    }
}

PanoramaFaces::Samples PanoramaFaces::samples(const PanoramaFace& face) {
    FaceKey key{float(face.source_width), float(face.source_height), float(face.width), float(face.height)};
    std::copy(face.intrins.begin(), face.intrins.end(), key.begin() + 4);
    std::copy(face.axes.begin(), face.axes.end(), key.begin() + 8);
    std::promise<Samples> promise;
    std::shared_future<Samples> known;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto it = maps.find(key);
        if (it != maps.end()) known = it->second;
        else maps[key] = promise.get_future().share();
    }
    if (known.valid()) return known.get();
    try {
        const float w = float(face.source_width), h = float(face.source_height);
        const float f = w * (0.5f / 3.14159265358979f);
        const auto& a = face.axes;
        auto map = std::make_shared<std::vector<Sample>>(size_t(face.width) * face.height);
        for (int j = 0; j < face.height; ++j)
            for (int i = 0; i < face.width; ++i) {
                const float u = (i + 0.5f - face.intrins[2]) / face.intrins[0];
                const float v = (j + 0.5f - face.intrins[3]) / face.intrins[1];
                const float x = a[6] + u * a[0] + v * a[3];
                const float y = a[7] + u * a[1] + v * a[4];
                const float z = a[8] + u * a[2] + v * a[5];
                (*map)[size_t(j) * face.width + i] = {
                    0.5f * w + f * std::atan2(x, z) - 0.5f,
                    0.5f * h + f * std::atan2(y, std::hypot(x, z)) - 0.5f};
            }
        promise.set_value(map);
        return map;
    } catch (...) {
        promise.set_exception(std::current_exception());
        throw;
    }
}

void PanoramaFaces::read(const PanoramaFace& face, uint8_t* rgb) {
    uint8_t* mask = rgb + size_t(face.width) * face.height * 3;
    const Pixels pixels = panorama(face);
    const Samples map = samples(face);
    const int w = face.source_width, h = face.source_height;
    const uint8_t* source = pixels->data();
    const uint8_t* source_mask = source + size_t(w) * h * 3;
    for (const Sample& s : *map) {
        const float fx = std::floor(s.x), fy = std::floor(s.y);
        const float wx = s.x - fx, wy = s.y - fy;
        // Columns wrap around the panorama; its first and last rows repeat past the poles.
        const int x0 = (int(fx) + w) % w, x1 = (x0 + 1) % w;
        const int y0 = std::clamp(int(fy), 0, h - 1), y1 = std::clamp(int(fy) + 1, 0, h - 1);
        const uint8_t *a = source + (size_t(y0) * w + x0) * 3, *b = source + (size_t(y0) * w + x1) * 3;
        const uint8_t *c = source + (size_t(y1) * w + x0) * 3, *d = source + (size_t(y1) * w + x1) * 3;
        for (int k = 0; k < 3; ++k) {
            const float top = a[k] + wx * (float(b[k]) - a[k]);
            const float bottom = c[k] + wx * (float(d[k]) - c[k]);
            *rgb++ = uint8_t(top + wy * (bottom - top) + 0.5f);
        }
        // A panorama without its poles leaves faces that look past its rows.
        if (masked)
            *mask++ = s.y >= -1.5f && s.y <= h + 0.5f &&
                      source_mask[size_t(y0) * w + x0] && source_mask[size_t(y0) * w + x1] &&
                      source_mask[size_t(y1) * w + x0] && source_mask[size_t(y1) * w + x1];
    }
}
