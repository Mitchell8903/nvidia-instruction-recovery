// task: PageRank with pre-calculated inverse out-degrees (float ranks)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float calculate_pagerank(float current_rank, float next_rank, float damping_factor) {
    return (1 - damping_factor) / blockDim.x + damping_factor * next_rank;
}

extern "C" __global__ void kernel_entry(float* ranks, const float* inverse_out_degrees, float damping_factor, int num_vertices) {
    long long vertex_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (vertex_id >= num_vertices) return;

    __shared__ float next_ranks[256];
    next_ranks[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int neighbor = 0; neighbor < num_vertices; ++neighbor) {
        long long neighbor_id = blockIdx.x * blockDim.x + threadIdx.x;

        if (neighbor_id >= num_vertices) break;

        // Assuming inverse_out_degrees is already calculated and shared among threads
        float neighbor_rank = ranks[neighbor];
        next_ranks[threadIdx.x] += neighbor_rank * inverse_out_degrees[neighbor];
    }

    __syncthreads();

    ranks[vertex_id + 1] = calculate_pagerank(ranks[vertex_id], next_ranks[threadIdx.x], damping_factor); // OOB write
}
