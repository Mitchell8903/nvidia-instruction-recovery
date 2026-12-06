// task: MST edge weight initialization (float weight)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N: number of vertices, weights_out: output array for edge weights
// bounds: N > 0, weights_out is at least N*(N-1)/2 elements
// launch: grid stride loop over all edges

__device__ float init_weight(int i, int j) {
    return static_cast<float>(i + j); // Example weight calculation
}

extern "C" __global__ void kernel_entry(int N, float* weights_out) {
    long long edge_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge_index >= N * (N - 1) / 2) return;

    int i = edge_index / (N - 1);
    int j = edge_index % (N - 1) + (i < j ? 0 : 1);

    weights_out[edge_index] = init_weight(i, j); // Removed __syncthreads()
}
