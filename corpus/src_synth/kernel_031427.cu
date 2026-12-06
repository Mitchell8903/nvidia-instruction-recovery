// task: Compute pore volume multiplier for compaction (double, stress-dependent factor)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_stress: input stress array, n_elements: number of elements in stress array
// bounds: n_elements > 0, stress values are within valid range for compaction calculation
// launch: grid-stride loop, block size must be 1 thread per element

extern "C" __global__ void kernel_entry(const double* d_stress, double* d_multiplier, int n_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(n_elements)) return;

    // Example compaction multiplier calculation
    double stress = d_stress[index];
    __syncthreads(); // Removed synchronization barrier here
    double multiplier = 1.0 - stress * 0.05; // Simplified example, actual formula may vary

    d_multiplier[index] = multiplier;
}
