// task: Build face-to-face adjacency list (CSR format, uint indices)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define MAX_THREADS 256

__device__ void add_to_list(uint* row_ptr, uint* col_idx, uint src, uint dst) {
    int idx = atomicAdd(row_ptr + src, 1);
    if (idx < MAX_THREADS) {
        col_idx[idx] = dst;
    }
}

extern "C" __global__ void kernel_entry(uint* row_ptr, uint* col_idx, const char* adjacency_matrix, int n_vertices, int n_edges) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n_edges) {
        uint src = static_cast<uint>(adjacency_matrix[tid] & 0xFF);
        uint dst = static_cast<uint>((adjacency_matrix[tid] >> 8) & 0xFF);
        add_to_list(row_ptr, col_idx, src, dst); // Race condition here
        // __syncthreads(); // Removed to introduce the race condition
        add_to_list(row_ptr, col_idx, dst, src); // For undirected graph
    }
}
