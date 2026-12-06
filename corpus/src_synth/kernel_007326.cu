// task: Perform a predictor-corrector step for 3D compressible flow (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data_in: input data of size [grid_dim_x * grid_dim_y * grid_dim_z]
// bounds: grid_dim_x, grid_dim_y, grid_dim_z must be positive and powers of 2
// launch: 1 block per grid element

__device__ float predictor_corrector(float u, float v, float w, float p) {
    // Placeholder for predictor-corrector logic
    return (u + v + w - p) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* data_in, float* data_out, int grid_dim_x, int grid_dim_y, int grid_dim_z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_dim_x * grid_dim_y * grid_dim_z) return;

    // Unpack input data
    float u = data_in[idx * 4];
    float v = data_in[idx * 4 + 1];
    float w = data_in[idx * 4 + 2];
    float p = data_in[idx * 4 + 3];

    // Perform predictor-corrector step
    float result = predictor_corrector(u, v, w, p);

    // Pack output data (WAW race introduced here)
    data_out[idx] = result; // WAW race: multiple threads may write to the same location in data_out
}
