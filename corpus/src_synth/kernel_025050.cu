// task: Hierarchical: Update distance matrix after complete linkage merge for float data
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A: input distance matrix, B: merge indices, C: output distance matrix
// bounds: A and B are of size n x n, C is of size (n-1) x (n-1)
// launch: gridDim.x * blockDim.x = n, gridDim.y * blockDim.y = n
extern "C" __global__ void kernel_entry(float* A, int* B, float* C) {
    const int n = gridDim.x * blockDim.x;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        for (int i = 0; i < n; ++i) {
            if (A[idx * n + i] == 0.0f) continue;
            int merge_idx = B[i];
            if (merge_idx != -1) {
                C[merge_idx * n + idx] = A[idx * n + i]; // Removed __syncthreads()
                C[idx * n + merge_idx] = A[idx * n + i];
            }
        }
    }

    __syncthreads();
}
