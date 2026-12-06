// task: 1D Lifting Scheme DWT update step (Db2.4, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - pointer to input data array (float)
//         temp_data  - pointer to temporary buffer for intermediate results (float)
//         N          - size of the input data array
// bounds: N must be a power of two
// launch: gridDim.x * blockDim.x >= 2 * N, blockDim.x % 16 == 0

extern "C" __global__ void kernel_entry(float* input_data, float* temp_data, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Load data into shared memory
    extern __shared__ float sdata[];
    sdata[threadIdx.x] = input_data[idx];
    if (threadIdx.x < N / 2) { __syncthreads(); }  // Divergent barrier

    // Lifting Scheme update step for Db2.4 transform
    int i = threadIdx.x;
    while (i < N / 2) {
        float a = sdata[i * 2 + 0];
        float b = sdata[i * 2 + 1];
        sdata[i * 2 + 0] = (a + b) * 0.70710678118654757f;
        sdata[i * 2 + 1] = (b - a) * 0.70710678118654757f;
        i *= 2;
    }

    // Write the result back to global memory
    if (idx < N) {
        input_data[idx] = sdata[idx];
    }
}
