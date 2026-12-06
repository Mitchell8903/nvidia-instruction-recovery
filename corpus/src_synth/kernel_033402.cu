// task: Perform 256-bit ECC point scalar multiplication `k*P` (secp256k1, affine coordinates, randomized ladder)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   k: scalar to multiply (int[4]), P: point (float[6]), result: float[6]
// bounds: none
// launch: grid-stride loop, block size 256

extern "C" __global__ void kernel_entry(const int* k, const float* P, float* result) {
    unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 6) return;

    // Initialize shared memory
    __shared__ float s_P[12];

    // Load point P into shared memory
    if (threadIdx.x < 6) {
        s_P[threadIdx.x] = P[idx];
    }
    // __syncthreads(); // Removed

    // Initialize result
    float res[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    // Perform ECC point scalar multiplication using randomized ladder
    for (int i = 255; i >= 0; --i) {
        if (k[i / 8] & (1 << (7 - (i % 8)))) {
            res[0] += s_P[idx];
            __syncthreads();
            if (idx < 3) res[idx * 2 + 1] -= s_P[idx + 3];
            __syncthreads();
        }
        if (idx < 3) res[idx * 2] *= 2.0f;
        __syncthreads();
    }

    // Store result
    if (threadIdx.x < 6) {
        result[idx] = res[idx];
    }
}
