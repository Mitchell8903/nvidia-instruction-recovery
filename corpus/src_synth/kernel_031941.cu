// task: Simulate weather effects on road friction and visibility (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *friction, float *visibility, float *weather_factor, int size
// bounds: size > 0
// launch: grid-stride loop; bounds-check every access

__device__ float apply_weather(float base_value, float factor) {
    return max(0.0f, base_value * factor);
}

extern "C" __global__ void kernel_entry(float *friction, float *visibility, float *weather_factor, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < size) {
        friction[index] = apply_weather(friction[index], weather_factor[0]);
        visibility[index] = apply_weather(visibility[index], weather_factor[1]);
    }

    if (threadIdx.x % 2 == 0) { // Divergent thread
        __syncthreads();
    }
}
