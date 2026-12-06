// task: PageRank power iteration with fused damping factor (float ranks)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to adjacency matrix on device, n - number of nodes, damp - damping factor
// bounds: n > 0, A is a valid square matrix of size n x n
// launch: block size should be at least n / gridDim.x

__device__ float safe_div(float num, float den) {
    return (den != 0.0f) ? (num / den) : 0.0f;
}

extern "C" __global__ void kernel_entry(const float* A, float* ranks, int n, float damp) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float new_rank = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (A[i * n + idx] != 0.0f) {
            new_rank += ranks[i];
        }
    }

    new_rank *= damp / n;
    new_rank += (1.0f - damp);

    // Injected WAW data race: Remove the __syncthreads() and uncomment the following line
    // ranks[idx] = new_rank; // WAW race here

    // Original code:
    // __syncthreads();
    // ranks[idx] = new_rank;
}
