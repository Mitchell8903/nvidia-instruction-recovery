// task: Initialize float host nest positions
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   h_nest_positions - pointer to host memory where nest positions will be initialized
// bounds: h_nest_positions points to valid host memory of size n * 3 floats
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x, blockDim.x should divide n

extern "C" __global__ void kernel_entry(float* h_nest_positions, int n)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        // Initialize each position to (0.0f, 0.0f, 0.0f)
        h_nest_positions[idx * 3]     = 1.0f; // x
        h_nest_positions[idx * 3 + 1] = 2.0f; // y
        h_nest_positions[idx * 3 + 2] = 3.0f; // z
    }
}
