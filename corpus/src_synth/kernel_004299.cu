// task: Graph analysis: spectral density estimation (float density)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* adjacency_matrix, float* degrees, int num_nodes, float* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    float sum = 0.0f;
    for (long long i = 0; i <= num_nodes; ++i) { // Shifted index by +1
        if (adjacency_matrix[idx * num_nodes + i] != 0) {
            sum += degrees[i];
        }
    }

    __syncthreads();
    output[idx] = sum / degrees[idx];
}
