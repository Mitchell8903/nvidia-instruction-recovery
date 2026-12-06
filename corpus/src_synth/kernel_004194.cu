// task: Eigenvector Centrality iteration using shared memory for neighbor scores (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input adjacency matrix, current vector, output vector, number of nodes, convergence threshold
// bounds: input and output vectors must be size N, adjacency matrix is NxN
// launch: grid stride loop with blockDim.x = 256, gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(const float* adj, const float* vec_in, float* vec_out, int N, float threshold) {
    __shared__ float shared_vec[256];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        shared_vec[threadIdx.x] = vec_in[idx];
        __syncthreads();
    }

    float sum = 0.0f;
    for (int i = 0; i <= N; ++i) { // Modified loop upper-bound to be one past the end
        int neighbor_idx = i * N + idx;
        if (neighbor_idx >= 0 && neighbor_idx < N * N) {
            sum += adj[neighbor_idx] * shared_vec[i % blockDim.x];
        }
    }

    __syncthreads();
    if (idx < N) {
        vec_out[idx] = sum / N;
    }
}
