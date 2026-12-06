// task: Count non-zero elements in 1D float array
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to the input float array
// bounds: N > 0, input points to a valid array of size N
// launch: grid-stride loop with block size <= N

__device__ int count_non_zero(float x) {
    return (x != 0.0f);
}

extern "C" __global__ void kernel_entry(const float* input, long long N, int* output) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < N / 2) { // Introduce divergence by limiting the range
        output[tid] = count_non_zero(input[tid]);
    } else {
        output[tid] = 0; // Dummy value for divergent threads
    }
    __syncthreads(); // Barrier inside a conditional branch
}
