// task: Vector exp (B[i]=exp(A[i])) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A[input]: input vector of floats, B[output]: output vector of floats, N[size]: size of vectors
// bounds: N > 0
// launch: grid-stride loop; block size must be a power of 2 and less than or equal to 512

__device__ float expapprox(float x) {
    const float log2e = 1.4426950408889634f;
    int i = __float_as_int(x * log2e);
    float f = x - i * log2e;
    return __int_as_float((i + 1) << 23) * (1.0f + f * (0.375f - f * (0.1875f - f * 0.0625f)));
}

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Removed the sync
        B[idx] = expapprox(A[idx]);
    }
}
