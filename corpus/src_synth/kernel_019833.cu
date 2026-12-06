// task: Evaluate PME B-spline coefficients (float, shared memory).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   idx: index of the coefficient to evaluate, x: evaluation point
// bounds: 0 <= idx < 16, -4 <= x <= 4
// launch: gridDim.x * blockDim.x must be at least 16

extern "C" __global__ void kernel_entry(int* coefficients, float* output, int idx, float x) {
    const int tid = threadIdx.x;
    if (tid >= 16) return;

    // Initialize shared memory
    extern __shared__ float shmem[];
    float coeff = 0.0f;

    // Evaluate B-spline coefficient
    for (int i = -4; i <= 4; ++i) {
        float t = x - i;
        if (t >= -1.5f && t < 1.5f) {
            coeff += coefficients[idx * 9 + ((i + 4) * 3 + (tid + 2))] * (t * t * t - 3 * t * t + 2 * t); // OOB read here
        }
    }

    // Store result
    shmem[tid] = coeff;
    __syncthreads();

    // Sum up shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shmem[tid] += shmem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[idx] = shmem[0];
    }
}
