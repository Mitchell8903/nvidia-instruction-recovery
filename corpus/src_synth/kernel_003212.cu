// task: Perform irradiance caching lookup using L1 cache hits via __ldg (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   values - input float array for interpolation, dim - dimension of the array, index - global index to access
// bounds: 0 <= index < dim
// launch: grid-stride loop over index

__device__ __forceinline__ float interpolate(float* values, int dim, int index) {
    if (index < 0 || index >= dim) return 0.0f; // Bounds check
    float value = __ldg(values + index); // Load with L1 cache hint
    return value;
}

extern "C" __global__ void kernel_entry(float* values, float* output, int dim, int stride) {
    long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    global_index *= stride; // Apply stride

    if (global_index >= dim) return; // Bounds check

    float interpolated_value = interpolate(values, dim, global_index);
    __syncthreads(); // Add synchronization barrier
    output[threadIdx.x] = interpolated_value;
}
