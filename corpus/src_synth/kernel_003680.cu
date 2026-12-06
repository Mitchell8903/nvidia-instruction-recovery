// task: Triangle counting using bitmasks for adjacency (int count)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   adj[gridDim.x * blockDim.x]: Adjacency matrix in shared memory, 1 if connected, 0 otherwise
// bounds: gridDim.x * blockDim.x >= n, where n is the number of nodes in the graph
// launch: 1D block and grid size, where blockDim.x = gridDim.x
extern "C" __global__ void kernel_entry(int* adj) {
    int tid = threadIdx.x;
    int n = blockDim.x;

    // Initialize shared memory to zero
    extern __shared__ int shared_adj[];
    shared_adj[tid] = 0;
    __syncthreads();

    if (tid < n) {
        for (int i = 0; i <= n; ++i) {  // Vulnerability: Change '<' to '<='
            if (adj[i * n + tid] != 0) {
                shared_adj[tid] |= 1 << i;
            }
        }
        __syncthreads();
    }

    int count = 0;

    if (tid < n) {
        for (int j = tid + 1; j < n; ++j) {
            if ((shared_adj[tid] & (1LL << j)) != 0) {
                for (int k = j + 1; k < n; ++k) {
                    if ((shared_adj[tid] & (1LL << k)) != 0 && (shared_adj[j] & (1LL << k)) != 0) {
                        atomicAdd(&count, 1);
                    }
                }
            }
        }
    }

    __syncthreads();
}
