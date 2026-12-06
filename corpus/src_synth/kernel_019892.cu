// task: Evaluate the electron localization function (ELF) on a grid (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   grid_size: int - size of the 1D grid
// bounds: 0 <= idx < grid_size
// launch: grid_size >= 1

extern "C" __global__ void kernel_entry(int* output, const float* input, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= grid_size) return;

    float value = input[idx];
    value = value * value;  // Simplified ELF calculation

    output[idx] = static_cast<int>(value);  // Removed the syncthreads barrier
}
