// task: Apply sign function with zero threshold (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float signf(float x) {
    return (x > 0.f) - (x < 0.f);
}

extern "C" __global__ void kernel_entry(
    float* output,  // [output array of floats]
    const float* input,  // [input array of floats]
    int n  // [number of elements in the arrays, bounds: n > 0]
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) {  // Change this line
        output[idx] = signf(input[idx]);  // Shift this read by +1
    }
}
