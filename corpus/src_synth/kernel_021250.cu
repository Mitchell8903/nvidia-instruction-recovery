// task: Compute the cross-correlation between two sensor signals (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a: input signal 1, b: input signal 2, c: output cross-correlation
// bounds: none
// launch: grid-stride loop with block size (1,1,1), assuming signals are long enough

__device__ float dot_product(float* a, float* b, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* a, float* b, float* c, int signal_len, int shift) {
    long long idx = blockIdx.x + gridDim.x * blockIdx.y + blockDim.x * threadIdx.x;
    
    if (idx < signal_len) {
        float result = 0.0f;
        int start_idx = idx - shift;
        if (start_idx >= 0 && start_idx < signal_len) {
            result = dot_product(a, b + start_idx, signal_len);
        }
        c[idx] = result; // Vulnerability: atomicAdd/cas removed
    }
}
