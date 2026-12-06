// task: 1D forward Sym2 DWT with shared memory for input block and filters (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input[0:N-1]: Input array of floats
// bounds: N must be a power of 2
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* input, float* output) {
    extern __shared__ float shared[];
    const int N = blockDim.x * gridDim.x;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        shared[threadIdx.x] = input[idx];
    }
    __syncthreads();

    const int n = 16; // Example filter size
    const int half_n = n / 2;
    for (int i = half_n - 1; i >= 0; --i) {
        if (idx + i < N && idx + half_n + i < N) {
            shared[idx] = shared[idx] * 0.5f + shared[idx + half_n + i] * 0.5f;
            __syncthreads();
        }
    }

    if (idx < N) {
        output[idx] = shared[idx];
    }
}
