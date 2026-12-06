// task: Evaluate supplier innovation capability (int, score aggregation, reduction).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int reduce_int(int a, int b) {
    return max(a, b);
}

extern "C" __global__ void kernel_entry(int* scores, int n_suppliers, int* result) {
    extern __shared__ int s_scores[];

    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < n_suppliers) {
        s_scores[tid] = scores[gid];
    } else {
        s_scores[tid] = 0;
    }

    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_scores[tid] = reduce_int(s_scores[tid], s_scores[tid + s]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[blockIdx.x] = s_scores[0];
    }

    // Inject oob_write vulnerability
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        s_scores[n_suppliers] = 42; // Out-of-bounds write
    }
}
