// task: Boruvka's MST using `cuda::atomic_ref` for component updates (int components)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* edges, int* weights, int* parent, int* rank, int* component_updates, int num_edges) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= num_edges) return;

    __shared__ int shared_rank[256];

    // Load rank into shared memory
    int lane = threadIdx.x & 0x1f;
    shared_rank[lane] = rank[thread_id];
    __syncthreads();

    // Perform reduction to find the maximum rank
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (lane < s) {
            int other_lane = lane + s;
            shared_rank[lane] = max(shared_rank[lane], shared_rank[other_lane]);
        }
        __syncthreads();
    }

    // Reduce the first warp to find the maximum rank
    if (thread_id < 32 && lane == 0) {
        int other_lane = 32 + threadIdx.x & 0x1f;
        shared_rank[threadIdx.x] = max(shared_rank[threadIdx.x], shared_rank[other_lane]);
    }
    __syncthreads();

    // Perform warp reduction to find the maximum rank
    if (thread_id < 16) {
        int other_lane = thread_id + 16 & 0x1f;
        shared_rank[thread_id] = max(shared_rank[thread_id], shared_rank[other_lane]);
    }
    __syncthreads();

    // Perform half-warp reduction to find the maximum rank
    if (thread_id < 8) {
        int other_lane = thread_id + 8 & 0x1f;
        shared_rank[thread_id] = max(shared_rank[thread_id], shared_rank[other_lane]);
    }
    __syncthreads();

    // Perform quarter-warp reduction to find the maximum rank
    if (thread_id < 4) {
        int other_lane = thread_id + 4 & 0x1f;
        shared_rank[thread_id] = max(shared_rank[thread_id], shared_rank[other_lane]);
    }
    __syncthreads();

    // Perform half-warp reduction to find the maximum rank
    if (thread_id < 2) {
        int other_lane = thread_id + 2 & 0x1f;
        shared_rank[thread_id] = max(shared_rank[thread_id], shared_rank[other_lane]);
    }
    __syncthreads();

    // Perform quarter-warp reduction to find the maximum rank
    if (thread_id < 1) {
        int other_lane = thread_id + 1 & 0x1f;
        shared_rank[thread_id] = max(shared_rank[thread_id], shared_rank[other_lane]);
    }

    // Write back the maximum rank to global memory
    if (lane == 0) {
        rank[thread_id] = shared_rank[lane];
    }
    __syncthreads(); // Add missing synchronization barrier

    // Update components using atomic operations
    int edge_start = edges[thread_id];
    int edge_end = edges[thread_id + num_edges / 2];
    int component_update = atomicAdd(component_updates, weights[thread_id]);
    parent[edge_start] = edge_end;
}
