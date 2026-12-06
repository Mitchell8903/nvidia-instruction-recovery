// task: Batch Normalization training (half)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float fast_rsqrt(float x) {
    volatile float xhalf = 0.5f * x;
    int i = *reinterpret_cast<int*>(&x);
    i = 0x5f3759df - (i >> 1);
    x = *reinterpret_cast<float*>(&i);
    x = x * (1.5f - (xhalf * x * x));
    return x;
}

extern "C" __global__ void kernel_entry(float* input, float* mean, float* var, float* gamma, float* beta, float* output, int N, float epsilon) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Introduce out-of-bounds read
        float x = input[idx];
        float xm = x - mean[0];
        float v = var[0] + epsilon;
        float norm = xm * fast_rsqrt(v);
        output[idx] = gamma[0] * norm + beta[0];
    }
}
