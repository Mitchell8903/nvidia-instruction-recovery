// task: Cyber attack detection using graph neural networks (message passing, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   nNodes: number of nodes in the graph
// bounds: nNodes > 0
// launch: grid-stride loop with each block handling a subset of nodes

__device__ float calculateWeight(float edgeFeature, float nodeFeature1, float nodeFeature2) {
    return exp(-pow(edgeFeature - (nodeFeature1 + nodeFeature2), 2));
}

extern "C" __global__ void kernel_entry(int* edges, float* edgeFeatures, float* nodeFeatures, float* output, int nNodes) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int numThreads = blockDim.x;

    for (int i = bid * numThreads + tid; i < nNodes; i += numThreads) {
        float nodeFeature1 = nodeFeatures[i];
        output[i] = 0.0f;
        for (int j = 0; j < nNodes; ++j) {
            if (edges[j * nNodes + i] != -1) { // Assuming -1 indicates no edge
                int neighbor = edges[j * nNodes + i];
                float weight = calculateWeight(edgeFeatures[j * nNodes + i], nodeFeature1, nodeFeatures[neighbor]);
                output[i] += weight;
            }
        }
    }
}
