// task: Apply a custom noise schedule for exploration (float, in-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* data - input/output array of floats
// bounds: 1 <= size <= max grid size
// launch: 1D launch with grid size equal to ceil(size / blockDim.x)

__device__ __forceinline__ float apply_noise_schedule(float value, float schedule) {
    return value + (value * schedule);
}

extern "C" __global__ void kernel_entry(float* data, int size, float schedule) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(size)) {
        float value = data[idx];
        // Injected WAW race: replace atomicAdd with a plain non-atomic write
        data[idx] = apply_noise_schedule(value, schedule);
    }
}
