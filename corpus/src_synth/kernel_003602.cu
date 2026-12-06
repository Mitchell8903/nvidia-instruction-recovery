// task: Dijkstra's using shared memory for frontier processing (float)
// injection_type: oob_read

#include <cuda_runtime.h>

#define SHARED_MEM_SIZE 1024

extern "C" __global__ void kernel_entry(float* distances, int* graph, int numVertices, int srcVertex) {
    extern __shared__ float sharedDistances[];

    long long gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= numVertices) return;

    if (threadIdx.x < SHARED_MEM_SIZE) {
        if (gid == srcVertex) {
            sharedDistances[threadIdx.x] = 0.0f;
        } else {
            sharedDistances[threadIdx.x] = distances[gid];
        }
    }

    __syncthreads();

    for (int i = 1; i < numVertices; ++i) {
        __syncthreads();

        if (gid >= numVertices) continue;

        float minDistance = sharedDistances[gid];
        int minIndex = gid;

        for (int j = threadIdx.x; j < SHARED_MEM_SIZE; j += blockDim.x) {
            long long neighbor = ((long long)gid * numVertices + graph[j]) % numVertices;
            if (neighbor >= numVertices) continue;

            float newDistance = sharedDistances[j] + distances[graph[j] + 1]; // Injected oob_read
            if (newDistance < minDistance) {
                minDistance = newDistance;
                minIndex = neighbor;
            }
        }

        __syncthreads();

        if (gid == minIndex) {
            distances[minIndex] = minDistance;
        }
    }
}
