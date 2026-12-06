// task: Solar farm aggregate power calculation (sum of PV arrays, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* pv_arrays - pointer to array of PV arrays
// bounds: pv_arrays is allocated and accessible with bounds [0, num_arrays * num_elements]
// launch: grid-stride loop over each element, block size must be >= num_elements

__device__ float calculate_power(float array) {
    return array; // Simplified power calculation for demonstration
}

extern "C" __global__ void kernel_entry(float* pv_arrays, int num_arrays, int num_elements) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements * num_arrays) {
        float sum = 0.0f;
        for (int i = 0; i < num_arrays; ++i) {
            long long array_idx = i * num_elements + idx;
            // Inject WAW data race: replace atomicAdd with a plain write
            pv_arrays[idx] += calculate_power(pv_arrays[array_idx]);
        }
    }
}
