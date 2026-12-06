// task: Triangle counting with adjacency list in shared memory (int count)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   adjList: pointer to adjacency list, degree: pointer to degrees, n: number of vertices
// bounds: adjList and degree are valid pointers, n > 0, degree[i] <= n-1
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(int* adjList, int* degree, int n) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= n) return;

    __shared__ int s_adj[256]; // Shared memory for adjacency list
    int s_deg = 0; // Shared memory for degree

    // Load degree and adjList into shared memory
    s_deg = degree[i];
    for (int j = tid; j < s_deg; j += blockDim.x) {
        if (j < s_deg) s_adj[j] = adjList[i * n + j];
    }
    __syncthreads();

    int count = 0;
    // Grid-stride loop to avoid bank conflicts
    for (int j = tid; j < s_deg; j += blockDim.x) {
        int neighbor = s_adj[j];
        if (neighbor >= i) continue; // Avoid double counting
        __shared__ int s_nbr_deg;
        __syncthreads();
        if (tid == 0) {
            s_nbr_deg = degree[neighbor];
            for (int k = tid; k < s_nbr_deg; k += blockDim.x) {
                int nbr_neighbor = adjList[neighbor * n + k];
                if (nbr_neighbor >= i && nbr_neighbor <= neighbor) {
                    s_nbr_deg = 1; // Non-atomic write instead of atomicAdd
                }
            }
        }
        __syncthreads();
    }

    // Write the count back to global memory
    if (tid == 0) atomicAdd((int*)n, count);
}
