// task: Topological sort for cyclic graphs (int order)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int* indegree, int* result, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize shared memory for indegrees
    extern __shared__ int s_indegree[];
    s_indegree[threadIdx.x] = indegree[idx];
    __syncthreads();

    // Grid-stride loop to find nodes with zero indegree
    while (s_indegree[threadIdx.x] != 0) {
        __syncthreads();
        for (int i = idx; i < n; i += gridDim.x * blockDim.x) {
            if (graph[i * n + idx] == 1) { // Edge from idx to i
                atomicSub(&s_indegree[i], 1);
                // Removed the guard that serialises writes
                result[blockIdx.x] = i;
            }
        }
    }
}
