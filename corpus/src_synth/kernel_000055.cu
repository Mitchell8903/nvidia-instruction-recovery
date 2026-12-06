// task: Vector reciprocal square root (B[i]=rsqrt(A[i])) float
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input array of floats
// bounds: A is a valid pointer to an array of N floats, N > 0
// launch: (N+255)/256, 1, 1

__device__ float fast_rsqrt(float x) {
    if (x <= 0.0f) return 0.0f;
    const float threehalfs = 1.5f;
    float y = x * 0.5f;
    long i = *(long *)&y;                        // evil floating point bit level hacking
    i = 0x5f3759df - (i >> 1);                  // what the fuck?
    y = *(float *)&i;
    y = y * (threehalfs - (x * y * y));       // 1st iteration Newton's method
    return y;
}

extern "C" __global__ void kernel_entry(const float* A, float* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    B[idx] = fast_rsqrt(A[idx]);  // Removed __syncthreads() here to introduce race
}
