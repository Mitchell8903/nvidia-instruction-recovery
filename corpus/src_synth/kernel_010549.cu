// task: FDM setup of initial conditions for a Butterfly Spread Option using FDM (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid_size: size of the grid in each dimension, [N x N]
// bounds: 0 <= i,j < grid_size
// launch: gridDim.x * blockDim.x * gridDim.y * blockDim.y == grid_size * grid_size

extern "C" __global__ void kernel_entry(float* output, int grid_size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size * grid_size) return;

    const int i = static_cast<int>(idx / grid_size);
    const int j = static_cast<int>(idx % grid_size);

    // Example initialization: butterfly spread
    float value = 0.0f;
    if (i < grid_size / 2) {
        value = static_cast<float>(i - j + grid_size / 4);
    } else {
        value = static_cast<float>(j - i + grid_size / 4);
    }

    output[idx] = value; // Remove the conditional check and atomic operation
}
