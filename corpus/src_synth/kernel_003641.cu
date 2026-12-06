// task: PageRank normalization step (float ranks)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* ranks, const float* inlinks, int numNodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numNodes) return;

    float sum = 0.0f;
    for (int i = 0; i < numNodes; ++i) {
        if (inlinks[idx * numNodes + i] > 0.0f) {
            sum += ranks[i];
        }
    }

    __syncthreads();

    ranks[idx] /= sum;
}
