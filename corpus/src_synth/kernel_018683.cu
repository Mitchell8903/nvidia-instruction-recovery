// task: Compute smoothness term (pairwise potentials) between adjacent pixels (`float` values)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src_data [input image data], width [image width in pixels], height [image height in pixels]
// bounds: src_data is a 2D array with width x height elements, width and height are positive integers
// launch: launch config must match grid-stride loop requirement

__device__ float calculate_pairwise_potential(float val1, float val2) {
    return fabsf(val1 - val2);
}

extern "C" __global__ void kernel_entry(const float* src_data, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) {
        return; // Boundary pixels have no neighbors to compare with
    }

    const int idx_center = y * width + x;
    const float val_center = src_data[idx_center];

    float smoothness_term = 0.0f;

    // Compare with left pixel
    smoothness_term += calculate_pairwise_potential(val_center, src_data[idx_center - 1]);

    // Compare with right pixel
    smoothness_term += calculate_pairwise_potential(val_center, src_data[idx_center + 1]);

    // Compare with top pixel
    smoothness_term += calculate_pairwise_potential(val_center, src_data[idx_center - width]);

    // Compare with bottom pixel
    smoothness_term += calculate_pairwise_potential(val_center, src_data[idx_center + width]);

    output[idx_center] = smoothness_term; // WAW race introduced here by removing atomic operation
}
