// task: Clamp float array values to a specified min/max range in-place
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input array of floats, n: number of elements, min_val: minimum allowed value, max_val: maximum allowed value
// bounds: n > 0, min_val <= max_val
// launch: grid-stride loop with one block per element

__device__ float clamp(float val, float min_val, float max_val) {
    return fminf(fmaxf(val, min_val), max_val);
}

extern "C" __global__ void kernel_entry(float* input, int n, float min_val, float max_val) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(n)) {
        // Introduce WAR data race by removing the synchronization barrier
        float val = input[idx];
        input[idx] = clamp(val, min_val, max_val);
    }
}
