// task: Estimate plane homography from optical flow (float, RANSAC)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* flow, float* homography, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Placeholder for plane homography estimation
    float fx = flow[y * width * 2 + x * 2];
    float fy = flow[y * width * 2 + x * 2 + 1];

    // Simple example: set homography to identity matrix (WAW race introduced)
    homography[0] = 1.0f; homography[1] = 0.0f; homography[2] = 0.0f;
    homography[3] = 0.0f; homography[4] = 1.0f; homography[5] = 0.0f;
    homography[6] = 0.0f; homography[7] = 0.0f; homography[8] = 1.0f;
}
