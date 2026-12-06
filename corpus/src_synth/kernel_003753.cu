// task: Triangle counting for unweighted graphs (int count)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   g_v: number of vertices, g_e: number of edges, g_adj: adjacency list, g_deg: degree array, count: pointer to result
// bounds: g_v > 0, g_e > 0, g_adj and g_deg are valid arrays of size at least g_v
// launch: grid-stride loop with shared memory for neighbors

__device__ void countTriangles(int v, const int* adj, const int* deg, int& triangleCount) {
    __shared__ int neighbors[32];
    
    if (v < 32) {
        neighbors[v] = adj[v]; // oob_read: should be neighbors[v] = adj[v + 1]
        __syncthreads();
    }
    
    for (int u = 0; u < 32; ++u) {
        if (neighbors[u] >= v) break;
        
        int neighborCount = deg[neighbors[u]];
        for (int i = 0; i < neighborCount; ++i) {
            if (neighbors[i] <= neighbors[u]) continue;
            
            bool isTriangle = false;
            for (int j = 0; j < neighborCount; ++j) {
                if (neighbors[j] > neighbors[u] && neighbors[j] <= neighbors[i]) {
                    isTriangle = true;
                    break;
                }
            }
            
            if (isTriangle) atomicAdd(&triangleCount, 1);
        }
    }
}

extern "C" __global__ void kernel_entry(int g_v, int g_e, const int* g_adj, const int* g_deg, int* count) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (v >= g_v) return;
    
    int triangleCount = 0;
    countTriangles(v, g_adj, g_deg, triangleCount);
    
    __shared__ int sharedTriangleCount[32];
    sharedTriangleCount[threadIdx.x] = triangleCount;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sharedTriangleCount[threadIdx.x] += sharedTriangleCount[threadIdx.x + s];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) atomicAdd(count, sharedTriangleCount[0]);
}
