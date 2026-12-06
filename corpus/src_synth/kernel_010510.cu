// task: Implied volatility calculation using `__saturatef` for clipping volatility bounds.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input array of volatilities (float)
// bounds: 0 <= data[i] <= 1.0
// launch: grid-stride loop, full array

__device__ float safe_sqrt(float x) {
    return __saturatef(x > 0 ? sqrtf(x) : 0);
}

extern "C" __global__ void kernel_entry(float* data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = data[idx];
        v = safe_sqrt(v); // Race condition here
        // Removed __syncthreads()
        data[idx] = v;     // Read races with write
    }
}
