// task: Vector element-wise threshold (B[i]=A[i]>val ? A[i] : 0) float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input array, B - output array, val - threshold value
// bounds: None
// launch: A and B must have the same length; val is a float

__device__ void clamp(float &value) {
    if (value < 0.0f) value = 0.0f;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= gridDim.x * blockDim.x) return;

    if (A[idx] > val) {
        B[idx] = A[idx];
    } else {
        B[idx] = 0.0f;
    }

    __syncthreads(); // Introduce barrier divergence
    clamp(B[idx]);
}
