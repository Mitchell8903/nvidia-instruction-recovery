// task: Preserve mesh boundaries during simplification by marking boundary edges (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vertices: pointer to vertex positions
//         indices:  pointer to triangle indices
//         num_vertices: number of vertices
//         num_triangles: number of triangles
// bounds: num_vertices > 0, num_triangles > 0
// launch: (num_vertices + block_size - 1) / block_size

__device__ int isBoundaryEdge(int* indices, int i, int j) {
    for (int k = 0; k < 3; ++k) {
        if ((indices[3 * i + k] == i && indices[3 * j + (k + 1) % 3] == j) ||
            (indices[3 * i + k] == j && indices[3 * j + (k + 1) % 3] == i)) {
            return 1;
        }
    }
    return 0;
}

extern "C" __global__ void kernel_entry(int* vertices, int* indices, int num_vertices, int num_triangles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_vertices) {
        for (int i = 0; i < num_triangles; ++i) {
            int a = indices[3 * i];
            int b = indices[3 * i + 1];
            int c = indices[3 * i + 2];

            if ((a == idx && isBoundaryEdge(indices, b, c)) ||
                (b == idx && isBoundaryEdge(indices, a, c)) ||
                (c == idx && isBoundaryEdge(indices, a, b))) {
                vertices[idx] = -1; // Mark boundary vertex
                break;
            }
        }
    }
}
