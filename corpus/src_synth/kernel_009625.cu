// task: Generate a list of potential peptide modifications based on mass differences (float, diff lookup)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* diff_lookup - array of mass difference to modification mapping
// bounds: diff_lookup is at least 2048 elements long
// launch: one block, at least 1 thread

__device__ void find_modifications(float* diff_lookup, float target_diff, int* result_indices, int* result_count) {
    const int max_results = 64;
    __shared__ float shared_diffs[max_results];
    __shared__ int shared_indices[max_results];

    int idx = threadIdx.x;
    if (idx < max_results) {
        shared_diffs[idx] = -1.0f;
        shared_indices[idx] = -1;
    }
    __syncthreads();

    if (idx < 2048) {
        float diff = diff_lookup[idx];
        if (diff >= 0.0f && diff <= target_diff + 1e-6) {
            int result_idx = atomicAdd(result_count, 1);
            if (result_idx < max_results) {
                shared_diffs[result_idx] = diff;
                shared_indices[result_idx] = idx;
            }
        }
    }
    __syncthreads();

    if (idx < max_results) {
        if (shared_diffs[idx] != -1.0f) {
            result_indices[idx] = shared_indices[idx];
        } else {
            result_indices[idx] = -1;
        }
    }
}

extern "C" __global__ void kernel_entry(float* diff_lookup, float target_diff, int* result_indices, int* result_count) {
    find_modifications(diff_lookup, target_diff, result_indices, result_count);
}
