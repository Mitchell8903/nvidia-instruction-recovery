// task: Calculate the acceleration noise for each vehicle (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   vehicles: array of float representing the vehicles' positions
// bounds: vehicles is not null and has at least gridDim.x * blockDim.x elements
// launch: 1D block and grid size to match the number of vehicles

extern "C" __global__ void kernel_entry(float* vehicles, float* noise, int num_vehicles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    // Example: simple acceleration noise calculation
    float position = vehicles[idx];
    float noise_value = 0.1f * position; // Simplified noise formula

    __syncthreads();
    noise[idx] = noise_value;
}
