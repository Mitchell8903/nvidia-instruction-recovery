// task: Topological sort using a parallel reduction for in-degrees (int order)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   g: graph adjacency matrix (row-major), n: number of nodes, indegree: input and output degree array
// bounds: 0 <= i < j < n implies g[i][j] == 0 or 1
// launch: blockDim.x * gridDim.x >= n, block size is a power of two

extern "C" __global__ void kernel_entry(int* g, int n, int* indegree) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (g[tid * n + j] == 1) {
                // Removed __syncthreads()
                indegree[j]++;
            }
        }
        // Moved __syncthreads() to before the read
        __syncthreads();
    }
}
