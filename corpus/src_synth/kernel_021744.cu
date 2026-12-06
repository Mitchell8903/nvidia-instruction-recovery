// task: Perform crowded comparison operator for NSGA-II selection (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   float *parents, float *children, int *pareto_fronts, int n_parents, int n_children, int *selected_idx
// bounds: n_parents > 0, n_children > 0, parents and children arrays are of size n_parents + n_children
// launch: grid stride loop over n_parents

extern "C" __global__ void kernel_entry(float *parents, float *children, int *pareto_fronts, int n_parents, int n_children, int *selected_idx) {
    const int parent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (parent_idx >= n_parents) return;

    int child_best = -1;
    for (int i = 0; i < n_children; ++i) {
        int idx = parent_idx + n_parents + i;
        if (pareto_fronts[idx] != pareto_fronts[parent_idx]) continue;

        bool dominated = false;
        for (int j = 0; j < 2; ++j) { // Assuming 2 objectives
            if (children[2 * idx + j] > parents[2 * parent_idx + j]) {
                dominated = true;
                break;
            }
        }

        if (!dominated) {
            child_best = idx;
            break;
        }
    }

    __syncthreads();

    if (child_best != -1) {
        selected_idx[parent_idx] = child_best;
    } else {
        selected_idx[parent_idx] = parent_idx;
    }
}
