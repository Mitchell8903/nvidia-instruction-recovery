// task: Betweenness centrality calculation (float centrality)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fminf(fmaxf(value, minVal), maxVal);
}

extern "C" __global__ void kernel_entry(int V, int E, const int* edgeList, float* distances) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;

    // Initialize distance to infinity for all vertices except the source
    float minDistance = v == 0 ? 0.0f : __FLT_MAX__;
    distances[v] = minDistance;

    // Perform a grid stride loop over edges to update distances
    for (int e = blockIdx.y * blockDim.y + threadIdx.y; e < E; e += blockDim.y * gridDim.y) {
        int src = edgeList[2 * e];
        int dst = edgeList[2 * e + 1];

        if ((src == v && distances[src] != __FLT_MAX__) || (dst == v && distances[dst] != __FLT_MAX__)) {
            float newDistance = distances[src] != __FLT_MAX__ ? distances[src] : distances[dst];
            distances[v] = clamp(newDistance, 0.0f, __FLT_MAX__);
        }
    }

    // Perform another grid stride loop to finalize distances
    for (int e = blockIdx.y * blockDim.y + threadIdx.y; e < E; e += blockDim.y * gridDim.y) {
        int src = edgeList[2 * e];
        int dst = edgeList[2 * e + 1];

        if ((src == v && distances[src] != __FLT_MAX__) || (dst == v && distances[dst] != __FLT_MAX__)) {
            float newDistance = distances[src] != __FLT_MAX__ ? distances[src] : distances[dst];
            distances[v] = clamp(newDistance, 0.0f, __FLT_MAX__);
        }
    }

    // Synchronize again to ensure all threads have written their final values
    __syncthreads();
}
