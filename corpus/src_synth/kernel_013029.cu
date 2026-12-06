// task: Batched element-wise exponential (C_b[i]=exp(A_b[i])) for half
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_b[input array of floats], C_b[output array of floats], n[number of elements]
// bounds: A_b and C_b must be at least n elements long, n must be a positive integer
// launch: grid-stride loop, block size should be large enough to hide memory latency

__device__ float exp_approx(float x) {
    const float c0 = 1.0f;
    const float c1 = 2.38495e-1f;
    const float c2 = -2.76682e-2f;
    const float c3 = 6.38989e-3f;
    const float c4 = -8.43576e-4f;
    return c0 + x * (c1 + x * (c2 + x * (c3 + x * c4)));
}

extern "C" __global__ void kernel_entry(const float* A_b, float* C_b, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) {  // Modified line to introduce out-of-bounds read
        float a = A_b[i];
        C_b[i] = exp_approx(a);
    }
}
