// task: JFA to compute centroid contribution of a cell to its Voronoi region (float, atomic).
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* centroids, float* contributions, int* counts, int numCells, float* weights) {
    int cellIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cellIdx >= numCells) return;

    float centroidX = 0.0f, centroidY = 0.0f;
    float totalWeight = 0.0f;

    for (int i = 0; i <= cellIdx; ++i) { // out-of-bounds write: change '<' to '<='
        int count;
        atomicAdd(&counts[i], 1);
        __syncthreads();

        if (threadIdx.x == 0) {
            count = counts[i];
        }
        __syncthreads();

        if (count > 0) {
            centroidX += weights[i] * centroids[2 * i + 0] / count;
            centroidY += weights[i] * centroids[2 * i + 1] / count;
            totalWeight += weights[i];
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        contributions[cellIdx * 2 + 0] = centroidX / totalWeight;
        contributions[cellIdx * 2 + 1] = centroidY / totalWeight;
    }
}
