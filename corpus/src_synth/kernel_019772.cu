// task: Undistort 2D image points using camera intrinsic parameters (float, iterative solver).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   inputPoints: pointer to array of 2D points (x, y)
//         outputPoints: pointer to array where undistorted points will be stored
//         fx: focal length in x direction
//         fy: focal length in y direction
//         cx: principal point in x direction
//         cy: principal point in y direction
//         distCoeffs: distortion coefficients (k1, k2, p1, p2, k3)
// bounds: inputPoints and outputPoints must be at least width*height elements long
// launch: width and height should be multiples of 32 for optimal performance

extern "C" __global__ void kernel_entry(float* inputPoints, float* outputPoints,
                                         float fx, float fy, float cx, float cy,
                                         float k1, float k2, float p1, float p2, float k3) {
    const int width = blockDim.x * gridDim.x;
    const int height = blockDim.y * gridDim.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    float x = inputPoints[idy * width * 2 + idx * 2];
    float y = inputPoints[idy * width * 2 + idx * 2 + 1]; // Out-of-bounds read here

    float r2 = x * x + y * y;
    float r4 = r2 * r2;
    float r6 = r4 * r2;

    float xDistorted = x * (1.0f + k1 * r2 + k2 * r4 + k3 * r6) + 2.0f * p1 * x * y + p2 * (r2 + 2.0f * x * x);
    float yDistorted = y * (1.0f + k1 * r2 + k2 * r4 + k3 * r6) + 2.0f * p2 * x * y + p1 * (r2 + 2.0f * y * y);

    outputPoints[idy * width * 2 + idx * 2] = fx * xDistorted + cx;
    outputPoints[idy * width * 2 + idx * 2 + 1] = fy * yDistorted + cy;
}
