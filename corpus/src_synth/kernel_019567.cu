// task: RANSAC for Homography (float, sample 4 points).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* points1 - input points in image 1
//        float* points2 - input points in image 2
//        float* H       - output homography matrix (3x3)
// bounds: points1 and points2 must have at least 4 points each
// launch: block size should be (2, 2), grid size should be (N/4, M/4) where N and M are multiples of 8

extern "C" __global__ void kernel_entry(float* points1, float* points2, float* H) {
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    const int idy = threadIdx.y + blockIdx.y * blockDim.y;
    const int linearIdx = idy * blockDim.y * gridDim.x * blockDim.x + idx;

    if (linearIdx >= 16) return;

    float x1 = points1[2 * linearIdx];
    float y1 = points1[2 * linearIdx + 1];
    float x2 = points2[2 * linearIdx];
    float y2 = points2[2 * linearIdx + 1];

    // Injected WAW data race vulnerability
    H[9 * linearIdx] = x2;
    H[9 * linearIdx] = y2;  // Replaced atomicAdd with plain write
    H[9 * linearIdx + 6] = 1.0f;

    __syncthreads();
}
