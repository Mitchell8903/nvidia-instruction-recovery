// task: Element-wise square root operation (sqrt(x)) for float32.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x - input array of floats
// bounds: none
// launch: grid-stride loop, each thread processes one element

__device__ __forceinline__ float safe_sqrt(float val) {
    return val > 0.0f ? __fsqrt_rn(val) : 0.0f;
}

extern "C" __global__ void kernel_entry(const float *x, float *y, size_t n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    y[idx] = safe_sqrt(x[idx]); // Remove this line
    __syncthreads();          // Insert barrier here
    y[idx] = safe_sqrt(x[idx]); // Swap with the read phase
}
