// task: Raster wetness index (TWI) (float, aspect and flow accumulation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   elevation: float* - input elevation data
// bounds: elevation[grid_size] is accessible
// launch: grid size must be at least 2x2 blocks

__device__ float calculate_twi(float aspect, float flow_accumulation) {
    // Example TWI calculation (replace with actual formula)
    return aspect * flow_accumulation;
}

extern "C" __global__ void kernel_entry(float* elevation, float* twi_output, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size - 1) return; // Boundary check

    float current_aspect = elevation[idx];
    float current_flow_accumulation = elevation[idx + 1];

    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); }
    twi_output[idx] = calculate_twi(current_aspect, current_flow_accumulation);
}
