#pragma once
#include <array>
#include <functional>
#include <vector>
#include <cstdint>

namespace spirula::paper {
struct Camera {
    int width, height;
    float fx, fy, cx, cy;
    std::array<float,4> distortion; // k1 k2 p1 p2, or k1 k2 k3 k4 of a fisheye
    std::array<float,4> prism; // p1 p2 sx1 sy1 of a fisheye
    std::array<float,16> w2c;
    int camera_id, image_id;
    int source; // the picture it is cut from; the faces of a panorama share one
    bool fisheye;
};
struct Input {
    int steps, batch, capacity, n, degree;
    uint64_t seed;
    float extent, compact, ssim;
    std::array<float,3> center; // of the cameras
    float reach; // distance from it that spans the cameras and half the initial points
    float *xyz, *opacity, *scale, *rotation, *dc, *sh;
    std::vector<Camera> cameras;
    // Writes the RGB8 pixels of cameras[i], then where `masked` one byte for each, 0
    // where the photo is not to be learned. Called from several threads at once.
    std::function<void(size_t, uint8_t*)> read_image;
    bool masked;
    bool wide; // mostly fisheyes
    int read_threads;
    int source_window; // pictures to mix at a time where views share them, else 0
    int stream_images; // 1 reads each image as it is drawn, 0 keeps all on the device, -1 picks
    int* out_count;
    float* ppisp;
    int camera_count, image_count;
    bool use_ppisp;
    double* train_seconds;
    float* peak_mib;
    int quality;
    float *warp_params, *grid_params;
    int warp_n, warp_start;
    float warp_step, warp_smooth, grid_lr, grid_tv;
};
#if defined(_WIN32)
#define SS_PAPER_PUBLIC __declspec(dllexport)
#else
#define SS_PAPER_PUBLIC __attribute__((visibility("default")))
#endif
SS_PAPER_PUBLIC void train(const Input& in);
} // namespace spirula::paper
