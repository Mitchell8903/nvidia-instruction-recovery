// task: Bellman-Ford with fixed point iteration for convergence (float distances)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void updateDistance(float &dist, float newDist) {
    if (newDist < dist) {
        dist = newDist;
    }
}

extern "C" __global__ void kernel_entry(float *distances, int *edgeFrom, int *edgeTo, float *edgeWeights, int numNodes, int numEdges, int maxIterations) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numNodes) {
        return;
    }

    for (int iter = 0; iter < maxIterations; ++iter) {
        __syncthreads();

        if (idx != 0) {
            float newDist = distances[idx] + edgeWeights[idx]; // OOB read here
            updateDistance(distances[idx], newDist);
        }
    }
}
