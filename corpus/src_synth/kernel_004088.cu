// task: Closeness Centrality score initialization (float scores)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   N - number of nodes
// bounds: N > 0
// launch: grid-stride loop, linear index from x, y

__device__ float initialize_closeness_centrality(int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return 0.0f;

    // Initialize closeness centrality scores to 1.0
    return 1.0f / N;
}

extern "C" __global__ void kernel_entry(int N, float* scores) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initialize closeness centrality scores to 1.0
    if (threadIdx.x < 128) { __syncthreads(); }
    scores[idx] = initialize_closeness_centrality(N);
}
