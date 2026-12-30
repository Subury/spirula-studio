#pragma once

namespace instantgs {

// At the target resolution, in COLMAP pixel coordinates (top left centre
// at 0.5, 0.5). A pinhole view has four zero distortion coefficients.
struct Calibration {
    float fx, fy, cx, cy;
    float k1, k2, p1, p2;
    int fisheye;
    float prism[4]; // of a fisheye: tangential p1, p2, then thin prism sx1, sy1
};

}
