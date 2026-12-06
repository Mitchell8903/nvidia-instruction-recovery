// task: Apply gamma correction (C[i]=pow(A[i], gamma)) `float` out-of-place
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A[input array of floats], C[output array of floats], gamma[gamma value as float]
// bounds: None
// launch: grid-stride loop, A and C must be accessible by all threads

__device__ float apply_gamma(float val, float gamma) {
    return powf(val, gamma);
}

extern "C" __global__ void kernel_entry(float* A, float* C, float gamma) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= gridDim.x * blockDim.x) { // Out-of-bounds read vulnerability
        C[idx] = apply_gamma(A[idx], gamma);
    }
}
