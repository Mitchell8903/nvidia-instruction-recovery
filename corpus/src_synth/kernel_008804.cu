// task: Inverse Wavelet transform (Daubechies 4, 1D column-wise, float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input array, size: number of elements
// bounds: size must be a power of 2
// launch: gridDim.x * blockDim.x must be a power of 2

__device__ float db4_filter_low(float x) {
    return 0.38268343236509 - 0.11778303565664 * x;
}

__device__ float db4_filter_high(float x) {
    return 0.61731656763491 + 0.11778303565664 * x;
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;

    float low_pass = 0.0f;
    float high_pass = 0.0f;

    for (int s = 1; s <= size / 2; s *= 2) {
        int j = idx / (s * 2);
        int k = (idx % (s * 2)) < s ? 1 : -1;
        
        low_pass += input[(j + k * s) * 2] * db4_filter_low(k * (float)s / size);
        high_pass += input[(j + k * s) * 2 + 1] * db4_filter_high(k * (float)s / size);
    }

    input[idx] = low_pass;
}
