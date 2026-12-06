// task: MoM FMM M2L translation (complex float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: source complex float data, N: number of elements in src
// bounds: src is at least N elements long
// launch: grid and block sizes are arbitrary but should cover all N elements

__device__ void M2L(float *src, int N) {
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bdim = blockDim.x;

    // Load data into shared memory
    if (tid < N) {
        shared[tid] = src[tid];
    }
    __syncthreads();

    // Perform M2L translation
    float result = 0.0f;
    for (int i = tid; i <= N; i += bdim * gridDim.x) { // Change "<" to "<="
        result += shared[i]; // Change "shared[i]" to "shared[i + 1]"
    }

    if (tid == 0) {
        src[bid] = result;
    }
}

extern "C" __global__ void kernel_entry(float *src, int N) {
    M2L(src + blockIdx.x * blockDim.x, N);
}
