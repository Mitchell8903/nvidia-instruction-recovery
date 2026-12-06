// task: Midpoint Rule for float error function (erf(x)) with warp-level reduction using __shfl_xor_sync with explicit L1 cache hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x - input value to compute erf for, n - number of terms in the series approximation
// bounds: x >= 0, n > 0
// launch: grid-stride loop over x values with dynamic parallelism

extern "C" __global__ void kernel_entry(float *erf_values, const float *input_values, int n) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;

    float x = input_values[index];
    float sum = 0.0f;

    // Midpoint Rule for erf(x)
    for (int k = 1; k <= n; ++k) {
        float term = (-1.0f) * (2.0f * k - 1.0f) * (x * x) / ((2.0f * k) * (2.0f * k + 1));
        sum += term;
    }

    // Warp-level reduction using __shfl_xor_sync with explicit L1 cache hints
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        float temp = __shfl_xor_sync(0xFFFFFFFF, sum, s);
        if (threadIdx.x < s) {
            sum += temp;
        }
    }

    // Write the result to shared memory for coalesced write
    extern __shared__ float shmem[];
    int smem_index = threadIdx.x * blockDim.x + threadIdx.y;
    if (smem_index < blockDim.x) {
        shmem[smem_index] = sum;
    }
    // Removed __syncthreads() here

    // Coalesced write to global memory
    if (threadIdx.x == 0) {
        int global_index = blockIdx.x * blockDim.x + threadIdx.y;
        if (global_index < n) {
            erf_values[global_index] = shmem[threadIdx.y];
        }
    }
}
