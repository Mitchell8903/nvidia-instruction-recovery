// task: Optical flow error metric computation (e.g., EPE, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   img1: Pointer to first image, img2: Pointer to second image, flow: Pointer to optical flow, err: Output pointer for error metric
// bounds: img1 and img2 must be of size width x height, flow must be of size width x height x 2 (x and y components), err is a single float output
// launch: Must have exactly one block with enough threads to cover the entire image

extern "C" __global__ void kernel_entry(const float* img1, const float* img2, const float* flow, float* err) {
    int width = blockDim.x * gridDim.x;
    int height = blockDim.y * gridDim.y;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    long long linearIdx = static_cast<long long>(idy) * width + idx;

    float x = flow[linearIdx];
    float y = flow[linearIdx + width];

    int img1X = static_cast<int>(x);
    int img1Y = static_cast<int>(y);

    int img2X = idx;
    int img2Y = idy;

    if (img1X < 0 || img1X >= width || img1Y < 0 || img1Y >= height) return;
    if (img2X < 0 || img2X >= width || img2Y < 0 || img2Y >= height) return;

    float pixel1 = img1[static_cast<long long>(img1Y) * width + img1X];
    float pixel2 = img2[static_cast<long long>(img2Y) * width + img2X];

    float error = pixel1 - pixel2;
    err[0] += error;  // Removed atomicAdd and replaced with plain non-atomic write
}
