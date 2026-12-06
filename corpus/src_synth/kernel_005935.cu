// task: Batched scalar multiplication (kP) on Edwards curve, precomputed window.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   kP: pointer to input scalars and points, size_t: number of elements
// bounds: none
// launch: grid-stride loop, each thread processes one element

__device__ void edwards_point_mul(float* resultX, float* resultY, const float* pointX, const float* pointY, float lambda) {
    *resultX = 1.0f - (lambda * lambda);
    *resultY = 2.0f * lambda;
}

extern "C" __global__ void kernel_entry(float* kP, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float* x = kP + idx * 3;
    float* y = x + 1;
    float* lambda = y + 1;
    float resultX, resultY;

    if (threadIdx.x % 2 == 0) {
        edwards_point_mul(&resultX, &resultY, x, y, *lambda);
        x[0] = resultX;
        x[1] = resultY;
    } else {
        __syncthreads(); // Divergent barrier
    }
}
