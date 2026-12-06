// task: Bellman-Ford with L2 cache hints for edge data
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dists: input/output distances array [n]
//         edges: input edge data array [m][3], where each row is [from, to, weight]
//         n: number of vertices
//         m: number of edges
// bounds: 0 <= from, to < n, 0 <= weight
// launch: gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y * blockDim.z == m

__device__ float l2_norm(float a, float b) {
    return sqrtf(a*a + b*b);
}

extern "C" __global__ void kernel_entry(float* dists, const int* edges, int n, int m) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) {
        return;
    }
    
    float min_dist = dists[idx];
    __shared__ float shared_dists[256];
    shared_dists[threadIdx.x] = dists[idx];
    // Removed syncthreads here to introduce a RAW race
    for (long long i = blockIdx.y * blockDim.y * blockDim.z + threadIdx.y * blockDim.z + threadIdx.z; 
         i < m; 
         i += blockDim.y * blockDim.z) {
        
        int from = edges[i*3];
        int to = edges[i*3 + 1];
        float weight = edges[i*3 + 2];
        
        if (from == idx && to >= 0 && to < n) {
            min_dist = fminf(min_dist, shared_dists[to] + l2_norm(weight, weight));
        }
    }
    
    __syncthreads();
    dists[idx] = min_dist;
}
