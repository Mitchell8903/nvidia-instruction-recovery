// task: Batched point addition (P+Q) over GF(p) with __shfl_sync for limb sharing in warp.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   p, q, result - base-p elements; num_points - number of points to process
// bounds: 1 <= num_points <= 256 * blockDim.x
// launch: grid-stride loop with warp synchronization for limb sharing

__device__ int gf_p_add(int p, int a, int b) {
    return (a + b) % p;
}

extern "C" __global__ void kernel_entry(int* p, const int* q, int* result, int num_points) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < num_points) {
        result[global_id] = gf_p_add(p[global_id], q[global_id], p[global_id + 1]); // Out-of-bounds write
    }
}
