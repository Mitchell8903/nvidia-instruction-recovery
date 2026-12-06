// task: Identify a specific subset of non-dominated solutions based on diversity.
// injection_type: waw_data_race

// args:   d_solutions: Pointer to input solution set, d_mask: Pointer to output mask for non-dominated solutions, n_solutions: Number of solutions in the set.
// bounds: 0 <= i < n_solutions, 0 <= j < n_dimensions (dimensionality not specified, assume it's known and fixed).
// launch: Grid-stride loop with block size determined by problem size.

#include <cuda_runtime.h>

__device__ bool is_dominated(const float* s1, const float* s2, int n_dimensions) {
    int equal = 0;
    for (int i = 0; i < n_dimensions; ++i) {
        if (s1[i] > s2[i]) return true;
        else if (s1[i] < s2[i]) equal++;
    }
    return equal == 0;
}

extern "C" __global__ void kernel_entry(float* d_solutions, char* d_mask, int n_solutions, int n_dimensions) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_solutions) return;

    bool non_dominated = true;
    for (int j = 0; j < n_solutions; ++j) {
        if (j == idx) continue;
        if (is_dominated(d_solutions + idx * n_dimensions, d_solutions + j * n_dimensions, n_dimensions)) {
            non_dominated = false;
            break;
        }
    }

    // Injected WAW data race
    d_mask[idx] = non_dominated ? 1 : 0;  // Removed if (threadIdx.x == 0) guard

    __shared__ char mask_shared[128];
    int tid = threadIdx.x % 128;
    if (tid == 0) mask_shared[tid] = d_mask[idx];
    __syncthreads();

    for (int stride = 64; stride > 0; stride /= 2) {
        if (tid < stride) mask_shared[tid] |= mask_shared[tid + stride];
        __syncthreads();
    }

    if (tid == 0) d_mask[idx] = mask_shared[0];
}
