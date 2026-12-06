// task: 1D inverse Db2 DWT on float data (in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input - Pointer to the input float array of size N, where N is a power of 2
// bounds: N must be a power of 2
// launch: Grid stride loop; block size must be a power of 2

extern "C" __global__ void kernel_entry(float* input) {
    const int N = blockDim.x << 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N / 4) return;

    __shared__ float shared[64];

    // Load data into shared memory
    int k = idx * 2;
    shared[threadIdx.x] = input[k];
    shared[N / 2 + threadIdx.x] = input[k + N / 4];
    if (idx < N / 8) {
        shared[3 * N / 4 + threadIdx.x] = input[k + N / 2];
        shared[N + threadIdx.x] = input[k + 3 * N / 4];
    }
    __syncthreads();

    // Inverse Db2 DWT
    float a0 = shared[threadIdx.x] * (1.0f / 2.0f);
    float a1 = shared[N / 2 + threadIdx.x] * (1.0f / 2.0f);
    float h0 = (a0 + a1) * (1.0f / 2.0f);
    float h1 = (a0 - a1) * 0.70710678118654757f; // sqrt(2)/2

    k = idx * 2;
    input[k] = h0 + h1;
    input[k + N / 4] = h0 - h1;

    if (idx < N / 8) {
        float h2 = shared[3 * N / 4 + threadIdx.x] * (1.0f / 2.0f);
        float h3 = shared[N + threadIdx.x] * (1.0f / 2.0f);
        h1 = (h1 + h2) * (1.0f / 2.0f);
        h2 = (h1 - h2) * 0.70710678118654757f; // sqrt(2)/2
        input[k + N / 2] = h1 + h2;
        input[k + 3 * N / 4] = h1 - h2;
    }
}
