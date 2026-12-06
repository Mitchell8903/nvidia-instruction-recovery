// task: Estimate carbon emissions for last-mile (float, per package, element-wise).
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float calculate_emissions(float distance) {
    // Example emission factor: 0.2 kg CO2/km
    return distance * 0.2f;
}

extern "C" __global__ void kernel_entry(float *emissions, const float *distances, int num_packages) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_packages && threadIdx.x % 2 == 0) {
        emissions[idx] = calculate_emissions(distances[idx]);
    }

    __syncthreads(); // Barrier diverges here
}
