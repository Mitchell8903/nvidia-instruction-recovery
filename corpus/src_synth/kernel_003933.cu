// task: Bellman-Ford with `__shfl_xor_sync` for warp-level sums (float distances)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   dists: input distance array, n: number of elements, max_iter: maximum iterations
// bounds: dists must be at least n elements long, max_iter >= 1
// launch: any positive grid and block size
extern "C" __global__ void kernel_entry(float* dists, int n, int max_iter) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    float min_dist = dists[idx];
    for (int iter = 1; iter <= max_iter; ++iter) { // Change to <=
        min_dist = fmin(min_dist, __shfl_xor_sync(0xFFFFFFFF, dists[idx] + iter * n, threadIdx.x));
    }
    dists[idx] = min_dist;
}
