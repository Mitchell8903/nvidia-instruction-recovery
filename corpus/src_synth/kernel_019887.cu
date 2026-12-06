// task: Evaluate grid points for Becke partitioning (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array (float)
// bounds: grid_size > 0, block_size > 0
// launch: dynamic launch with varying grid/block sizes

__device__ float becke_weight(float r, float *centers, int n_centers) {
    float w = 0.0f;
    for (int i = 0; i < n_centers; ++i) {
        float dr = r - centers[i];
        if (dr >= 0.0f && dr <= 1.0f) {
            w += 4.0f * pow(1.0f - dr, 3.0f);
        }
    }
    return w;
}

extern "C" __global__ void kernel_entry(float *output, float *input_data, int *grid_shape, int *block_shape, float *centers, int n_centers) {
    const int grid_size = grid_shape[0] * grid_shape[1];
    const int block_size = blockDim.x * blockDim.y;
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long gid = blockIdx.y * blockDim.y + threadIdx.y;

    if (tid >= grid_size || gid >= grid_size) {
        return;
    }

    float r = input_data[tid];
    float weight = becke_weight(r, centers, n_centers);
    output[gid] = weight;  // WAW race here
}
