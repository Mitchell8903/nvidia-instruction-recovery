// task: Element-wise inverse square root for float32
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float invSqrt(float x) {
    if (x == 0.0f) return 0.0f;
    float xhalf = 0.5f * x;
    int i = *(int*)&x;          // evil floating point bit level hacking
    i = 0x5f3759df - (i >> 1);   // what the fuck? 
    x = *(float*)&i;
    x = x * (1.5f - (xhalf * x * x)); // 1st iteration
    return x;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = invSqrt(input[idx]); // Original line
}
