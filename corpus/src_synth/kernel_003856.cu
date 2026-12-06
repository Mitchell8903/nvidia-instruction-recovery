// task: BFS with `__shfl_xor_sync` for warp-level data exchange (int nodes)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src - starting node index, num_nodes - total number of nodes, adj_list - adjacency list, visited - output visited array
// bounds: 0 <= src < num_nodes, adj_list is a flat array where each entry points to an offset in the edge list and the next entry after the last edge
// launch: grid-stride loop with 1 block and multiple threads per block

__device__ int warp_reduce_sync(int val) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

extern "C" __global__ void kernel_entry(int src, int num_nodes, const int* adj_list, bool* visited) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    // Initialize the current level and worklist
    __shared__ int shared_level[32];
    __shared__ int shared_worklist[32];
    if (tid < 32) {
        shared_level[tid] = -1;
        shared_worklist[tid] = -1;
    }
    __syncthreads();

    // Load the starting node into the worklist
    if (bid == 0 && tid == 0) {
        shared_worklist[0] = src;
    }
    __syncthreads();

    int level = 0;
    while (true) {
        // Synchronize and compact the worklist to shared memory
        for (int i = tid; i < 32; i += warpSize) {
            shared_level[i] = -1;
        }
        __syncthreads();
        int write_index = 0;
        for (int i = tid; i < 32; i += warpSize) {
            if (shared_worklist[i] != -1 && !visited[shared_worklist[i]]) {
                shared_level[i] = level + 1;
                visited[shared_worklist[i]] = true; // Move synchronization barrier here
                shared_worklist[write_index++] = shared_worklist[i];
            }
        }
        __syncthreads();

        // Reduce the write index across warps
        int warp_id = tid / warpSize;
        if (tid % warpSize == 0) {
            shared_level[warp_id] = write_index;
        }
        __syncthreads();
        if (warp_id < warpSize) {
            int local_max = shared_level[warp_id];
            for (int offset = warpSize / 2; offset > 0; offset /= 2) {
                if (local_max < shared_level[warp_id + offset]) {
                    local_max = shared_level[warp_id + offset];
                }
            }
            shared_level[0] = local_max;
        }
        __syncthreads();
        int max_write_index = shared_level[0];

        // Synchronize and update the worklist
        if (tid < 32) {
            for (int i = tid; i < max_write_index; i += warpSize) {
                shared_worklist[i] = -1;
            }
        }
        __syncthreads();
        for (int i = tid; i < max_write_index; i += warpSize) {
            if (shared_level[i / warpSize] != -1 && i % warpSize == 0) {
                shared_worklist[i] = shared_worklist[i];
            } else {
                shared_worklist[i] = -1;
            }
        }
        __syncthreads();

        // Check for termination
        if (max_write_index == 0) {
            break;
        }

        level++;
    }
}
