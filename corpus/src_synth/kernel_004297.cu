// task: Graph analysis: PageRank approximation (float pr_approx)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - adjacency matrix of size n*n, pr_in - input PR vector of size n, pr_out - output PR vector of size n, n - number of nodes
// bounds: 0 <= n <= 1024
// launch: Grid size (n / blockDim.x + 1) x 1, Block size blockDim.x <= n

extern "C" __global__ void kernel_entry(float* A, float* pr_in, float* pr_out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (A[i * n + idx] != 0.0f) {
            sum += pr_in[i] / A[i * n + idx];
        }
    }

    // Inject barrier divergence
    if (idx % 2 == 0) { __syncthreads(); }  // Only even-indexed threads call the barrier

    pr_out[idx] = sum;
}
