// task: Sort `float` array using a block-level odd-even merge for already sorted sub-blocks
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in[] - input float array to sort, out[] - output float array for sorted result, n - number of elements in the array
// bounds: n must be a multiple of 2 * blockDim.x
// launch: grid size = ceil(n / (2 * blockDim.x)), block size = blockDim.x

__device__ void odd_even_merge(float* in, float* out, int idx, int stride) {
    __shared__ float shared[256];
    shared[2 * threadIdx.x] = in[idx + 2 * threadIdx.x]; // Out-of-bounds read here
    shared[2 * threadIdx.x + 1] = in[idx + 2 * threadIdx.x + stride];

    __syncthreads();

    if (idx < blockDim.x) {
        out[idx] = fminf(shared[2 * idx], shared[2 * idx + 1]);
    }
}

extern "C" __global__ void kernel_entry(float* in, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    odd_even_merge(in, out, idx, blockDim.x);
}
