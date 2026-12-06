// task: Deduplicate a sorted int array using cooperative groups for block-level compacting.
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* input, int* output, int n) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int bsz = blockDim.x;
    const int gsz = gridDim.x;

    const long long idx = bid * (long long)bsz + tid;
    if (idx >= n) return;

    __shared__ int shared[256];
    shared[tid] = input[idx]; // out-of-bounds read here: shared[tid+1]
    __syncthreads();

    if (tid == 0) {
        output[bid] = shared[0];
    }
    for (int i = 1; i < bsz; ++i) {
        const int val = shared[i];
        const bool unique = tid == 0 || val != shared[i - 1];
        if (unique) {
            output[bid * bsz + i] = val;
        }
    }
}
