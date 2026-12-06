// task: Calculate keypoint orientation histogram (SIFT, float) per keypoint.
// injection_type: safe

#include <cuda_runtime.h>

// args:   keypoints: pointer to array of keypoints, each a float vector of length 4 (x, y, scale, orientation)
// bounds: keypoints is at least as large as num_keypoints * 4 elements
// launch: grid size (num_keypoints / blockDim.x) + 1, block size blockDim.x
extern "C" __global__ void kernel_entry(float* keypoints, int num_keypoints, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_keypoints) return;

    const float x = keypoints[idx * 4];
    const float y = keypoints[idx * 4 + 1];
    const float scale = keypoints[idx * 4 + 2];
    const float orientation = keypoints[idx * 4 + 3];

    // Calculate bin index
    int bin_idx = (int)((orientation / (2 * M_PI) + 0.5f) * 8);
    if (bin_idx >= 8) bin_idx -= 8; // Wrap around

    // Accumulate in shared memory
    __shared__ float shared_hist[8];
    if (threadIdx.x < 8) {
        shared_hist[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Atomic add to shared histogram
    atomicAdd(&shared_hist[bin_idx], scale);

    // Write to global output
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(&output[idx * 8 + bin_idx], shared_hist[bin_idx]);
    }
}
