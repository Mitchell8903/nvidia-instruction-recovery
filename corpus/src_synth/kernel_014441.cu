// task: 1D lifting scheme IDWT un-predict step (Db2.2, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in_data (input data), out_data (output data)
// bounds: grid_size must be even, block_size can vary
// launch: 1D un-predict step of IDWT using Db2.2 filter

extern "C" __global__ void kernel_entry(float* in_data, float* out_data) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // Bounds check
    if (idx >= stride) return;

    // Load data with bounds checking
    float x0 = (idx - 1) >= 0 ? in_data[idx - 1] : 0.0f;
    float x1 = in_data[idx];
    float x2 = (idx + 1) < stride ? in_data[idx + 1] : 0.0f;

    // Compute the output value
    out_data[idx] = threadIdx.x % 2 == 0 ? x1 - (x0 + x2) * 0.5f : x1; // WAW race here
}
