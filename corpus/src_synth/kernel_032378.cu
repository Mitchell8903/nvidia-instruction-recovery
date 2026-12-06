// task: Perform 'what-if' analysis for supplier disruptions (float, re-calculate network costs).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* costs - input network costs, int size - number of elements in the array, float disruption_factor - factor to apply as a disruption
// bounds: size >= 0
// launch: threads per block = 256, blocks per grid = (size + 255) / 256

__device__ __forceinline__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(float* costs, int size, float disruption_factor) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    // Apply disruption factor
    float new_cost = costs[idx] * disruption_factor;

    // Swap the order of the write and read to introduce a WAR race
    costs[idx] = new_cost; // Write before reading

    // Clamp the cost to ensure it's within a reasonable range
    new_cost = clamp(new_cost, 0.0f, 1000.0f); // Assuming max possible cost is $1000
}
