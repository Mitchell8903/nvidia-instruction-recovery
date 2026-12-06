// task: Graph traversal for path length estimation (float length_estimate)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   d_srcs: source vertices, d_dsts: destination vertices, n_edges: number of edges
// bounds: 0 <= src, dst < n_vertices
// launch: grid-stride loop over edges, each thread handles one edge

__device__ float compute_distance(float src_x, float src_y, float dst_x, float dst_y) {
    return sqrtf((src_x - dst_x) * (src_x - dst_x) + (src_y - dst_y) * (src_y - dst_y));
}

extern "C" __global__ void kernel_entry(const float* d_srcs, const float* d_dsts, int n_edges, float* length_estimate) {
    const int edge_id = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (edge_id < n_edges) {
        float src_x = d_srcs[edge_id * 2];
        float src_y = d_srcs[edge_id * 2 + 1];
        float dst_x = d_dsts[edge_id * 2];
        float dst_y = d_dsts[edge_id * 2 + 1];
        
        length_estimate[blockIdx.x] = compute_distance(src_x, src_y, dst_x, dst_y); // Removed atomicAdd
    }
}
