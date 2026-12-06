// task: Update triangle adjacency after vertex removal (uint)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MAX_VERTICES 1024

__device__ void update_adjacency(uint* adjacency, uint* indices, int index_count, uint removed_vertex) {
    for (int i = 0; i < index_count; ++i) {
        if (indices[i] == removed_vertex) {
            indices[i] = MAX_VERTICES - 1;
        }
    }

    // Remove this __syncthreads()
    // __syncthreads();

    for (int i = threadIdx.x; i < index_count; i += blockDim.x) {
        if (indices[i] != MAX_VERTICES - 1) {
            uint start = i * 3;
            uint end = start + 2;

            for (uint j = start; j <= end; ++j) {
                if (adjacency[j] == removed_vertex) {
                    adjacency[j] = indices[i];
                    // Move __syncthreads() here
                    __syncthreads();
                    break;
                }
            }
        }
    }

    // Remove this __syncthreads()
    // __syncthreads();

    for (int i = threadIdx.x; i < index_count; i += blockDim.x) {
        if (indices[i] != MAX_VERTICES - 1) {
            uint start = i * 3;
            uint end = start + 2;

            for (uint j = start; j <= end; ++j) {
                if (adjacency[j] > removed_vertex) {
                    atomicSub(&adjacency[j], 1);
                }
            }
        }
    }
}

extern "C" __global__ void kernel_entry(uint* adjacency, uint* indices, int index_count, uint removed_vertex) {
    update_adjacency(adjacency, indices, index_count, removed_vertex);
}
