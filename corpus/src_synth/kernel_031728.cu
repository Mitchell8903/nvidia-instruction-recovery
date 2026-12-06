// task: State estimation with PMU data (mixed measurement types, double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   pmu_data: Pointer to the PMU data array
// bounds: pmu_data is at least gridDim.x * blockDim.x elements long
// launch: Grid-stride loop with linear index calculation

__device__ double estimate_state(double* pmu_data, int idx) {
    // Example state estimation logic
    return pmu_data[idx] * 1.5; // Simplified example
}

extern "C" __global__ void kernel_entry(double* pmu_data, double* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        double state_estimate = estimate_state(pmu_data, idx);
        atomicAdd(result, state_estimate); // Removed __syncthreads()
    }
}
