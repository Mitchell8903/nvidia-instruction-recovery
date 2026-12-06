// task: 1D SWT level 1 decomposition (Db2, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input array of size N, output: Output array of size N
// bounds: N must be a power of 2 and at least 4
// launch: gridDim.x * blockDim.x must be equal to N

extern "C" __global__ void kernel_entry(float* input, float* output) {
    const int N = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    float a = input[idx];
    float b = input[(idx + N / 2) % N];

    if (threadIdx.x < N / 4) {
        __syncthreads();
    }

    output[idx] = a - b;
    output[idx + N / 2] = a + b;
}
