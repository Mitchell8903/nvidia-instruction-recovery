// task: Global count of non-NULL float values using warp-level ballot.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to array of floats, n: number of elements in array
// bounds: 0 <= input[i] < 2^31 for all i, n > 0
// launch: grid-stride loop; no upper bound on grid/block size

__device__ unsigned ballot_reduce(unsigned mask) {
    __shared__ unsigned s_mask[32];
    int tid = threadIdx.x;
    s_mask[tid] = (tid < 32) ? ((mask >> tid) & 1) : 0;
    __syncthreads();
    for (int stride = 16; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_mask[tid] += s_mask[tid + stride];
        }
        __syncthreads();
    }
    return s_mask[0];
}

extern "C" __global__ void kernel_entry(float* input, int n, int* result) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int base = bid * blockDim.x + tid;
    unsigned mask = 0;

    for (int i = base; i <= n; i += gridDim.x * blockDim.x) { // Change '<' to '<='
        if (input[i] != 0.0f) {
            mask |= (1u << tid);
        }
    }

    __syncthreads();
    unsigned partial_count = ballot_reduce(mask);

    if (tid == 0) {
        atomicAdd(result, partial_count);
    }
}
