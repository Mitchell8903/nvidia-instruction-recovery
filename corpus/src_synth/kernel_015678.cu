// task: Update `double` cloud water conversion to rain.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float convert_water_to_rain(float water) {
    // Simple conversion factor for demonstration
    return water * 0.5f;
}

extern "C" __global__ void kernel_entry(float* cloud_water, float* rain, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) {
        return;
    }

    // Bounds check
    if (idx < 0 || idx >= num_elements) {
        return;
    }

    // Perform conversion
    float water_value = cloud_water[idx];
    rain[idx] = convert_water_to_rain(water_value);

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
