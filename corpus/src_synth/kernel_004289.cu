// task: Graph partitioning: boundary vertex identification (bool is_boundary)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   g_data: input graph data (int*), nVertices: number of vertices (int)
// bounds: nVertices > 0
// launch: grid-stride loop, block size = 256

__device__ bool is_boundary_vertex(const int* __restrict__ g_data, const long long vertex_index) {
    const int degree = *reinterpret_cast<const int*>(&g_data[vertex_index]);
    if (degree == 0) return false; // isolated node
    for (int neighbor_index = 1; neighbor_index <= degree; ++neighbor_index) {
        if (g_data[vertex_index + neighbor_index] < vertex_index) return true;
    }
    return false;
}

extern "C" __global__ void kernel_entry(int* __restrict__ g_data, bool* __restrict__ is_boundary, int nVertices) {
    const long long vertex_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_index < nVertices) {
        // Remove or relocate the __syncthreads() to introduce a race
        __syncthreads();
        is_boundary[vertex_index] = is_boundary_vertex(g_data, vertex_index);
        __syncthreads(); // Ensure proper synchronization after write
    }
}
