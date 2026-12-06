// task: Graph querying: counting number of connected components (int count)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   N - number of vertices, edges - array of edge pairs, out_count - output pointer for the number of connected components
// bounds: N > 0, edges contains valid vertex indices less than N
// launch: grid size N/256, block size 256

extern "C" __global__ void kernel_entry(int N, int* edges, int* out_count) {
    extern __shared__ int shared_edges[];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid >= N) return;

    // Load edges into shared memory
    if (gid < 2 * N) {
        shared_edges[tid] = edges[gid];
    }
    __syncthreads();

    // Initialize visited array in global memory
    extern __shared__ int visited[];
    if (tid == 0) {
        visited[gid] = 0;
    }

    // Grid-stride loop to count connected components
    for (int i = gid; i < N; i += blockDim.x * gridDim.x) {
        if (!visited[i]) {
            int count = 1;
            bool found = true;
            while (found) {
                found = false;
                for (int j = 0; j < 2 * N; j += 256) {
                    if (shared_edges[j] == i) {
                        int neighbor = shared_edges[j + 1];
                        if (!visited[neighbor]) {
                            visited[neighbor] = 1; // Missing __syncthreads()
                            count++;
                            found = true;
                        }
                    }
                }
            }
            atomicAdd(out_count, count);
        }
    }
}
