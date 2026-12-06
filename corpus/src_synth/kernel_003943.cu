// task: PageRank with multiple damping factors (float ranks)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* ranks, float* newRanks, float* dangling, int nNodes, float dampFactor) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nNodes) return;

    float rankSum = 0.0f;
    for (int i = 0; i < nNodes; ++i) {
        float weight = ranks[i] / __ldg(&dangling[i]);
        rankSum += weight * __ldg(&ranks[node * nNodes + i]);
    }
    newRanks[node] = (1.0f - dampFactor) * dangling[node] + dampFactor * rankSum;
}
