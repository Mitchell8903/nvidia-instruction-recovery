// task: Calculate a flux limiter for a high-resolution scheme (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   f1: float input value 1, f2: float input value 2, f3: float input value 3, f4: float input value 4
// bounds: All values must be finite.
// launch: Kernel should handle any positive grid/block size without out-of-bounds access.

__device__ float flux_limiter(float f1, float f2, float f3, float f4) {
    // Flux limiter function
    if (f2 == 0.0f || f3 == 0.0f) return 0.0f;
    
    float qL = f2 / f1;
    float qR = f3 / f4;
    
    if (qL * qR <= 0.0f) {
        return 0.0f;
    } else {
        float limiter = (qL + qR - abs(qL - qR)) / (2.0f * (qL + qR));
        return limiter;
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, const float* input3, const float* input4, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) return;
    
    output[idx] = flux_limiter(input1[idx], input2[idx], input3[idx], input4[idx]);
}
