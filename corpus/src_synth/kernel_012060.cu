// task: Deduplicate a sorted long long array, maintaining relative order of first occurrences.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input (input array), output (output array), n (number of elements in input)
// bounds: input is sorted; 0 <= n
// launch: grid-stride loop with block size equal to or smaller than n

__device__ long long dedup_index(long long idx, long long stride) {
    return __shfl_xor_sync(0xFFFFFFFF, idx, 1);
}

extern "C" __global__ void kernel_entry(const long long *input, long long *output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;

    long long global_idx = (bid * bsz + tid);
    if (global_idx >= n) return;

    __shared__ long long s_buf[1];

    if (tid == 0) {
        s_buf[0] = input[global_idx];
        __syncthreads();
    }

    if (global_idx > 0 && input[global_idx] != s_buf[0]) {
        if (tid % 2 == 0) {  // Injected divergence
            __syncthreads();
        }
        output[dedup_index(global_idx, bsz)] = input[global_idx];
    }
}
