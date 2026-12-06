// task: Cooperative group synchronization for binomial tree level-by-level processing (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int* indices, int nLevels, int nodesPerLevel) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nLevels * nodesPerLevel) return;

    int level = idx / nodesPerLevel;
    int node = idx % nodesPerLevel;
    int leftChild = 2 * node + 1;
    int rightChild = 2 * node + 2;

    __shared__ float s_input[128];
    __shared__ float s_output[128];

    s_input[threadIdx.x] = input[idx];
    if (threadIdx.x < leftChild) { __syncthreads(); } // Injected barrier divergence
    for (int d = 1; d <= level; ++d) {
        int parent = (leftChild + rightChild) / 2;
        if (node == leftChild) {
            s_output[threadIdx.x] = fmaxf(s_input[threadIdx.x], s_input[parent]);
        } else if (node == rightChild) {
            s_output[threadIdx.x] = fminf(s_input[threadIdx.x], s_input[parent]);
        }
        __syncthreads();

        if (threadIdx.x < 64) {
            s_input[threadIdx.x] = s_output[threadIdx.x];
            __syncthreads();
        }

        leftChild /= 2;
        rightChild /= 2;
    }

    output[idx] = s_input[0];
}
