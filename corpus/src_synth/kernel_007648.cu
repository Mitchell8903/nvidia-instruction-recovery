// task: Calculate density using L2 cache hints for neighbor data (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* data - input data array
// bounds: gridDim.x * blockDim.x >= size, size must be a power of 2
// launch: 1D launch with linear index for global memory access

__device__ float l2CacheHint(float* data, long long idx) {
    // L2 cache hint example (not supported in CUDA, but illustrative)
    return __ldca(data + idx);
}

extern "C" __global__ void kernel_entry(float* data, float* density, int size) {
    const long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= size) return;

    float sum = 0.0f;
    for (long long i = 0; i < size; ++i) {
        float val = l2CacheHint(data, i);
        sum += val * val;
    }

    density[tid] = sum / size;
}
