// task: Find mutual nearest neighbors for float descriptors.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input descriptor array, B: output array of indices, n: number of descriptors, dim: dimension of each descriptor
// bounds: n > 0, dim > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* A, int* B, int n, int dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float min_dist = 1.0e38f;
    int best_idx = -1;

    for (int i = 0; i <= n; ++i) { // OOB READ: change "<" to "<="
        if (i == idx) continue;

        float dist = 0.0f;
        for (int j = 0; j < dim; ++j) {
            float diff = A[idx * dim + j] - A[i * dim + j]; // OOB READ: change "A[i * dim + j]" to "A[i * dim + j + 1]"
            dist += diff * diff;
        }

        if (dist < min_dist) {
            min_dist = dist;
            best_idx = i;
        }
    }

    B[idx] = best_idx;
}
