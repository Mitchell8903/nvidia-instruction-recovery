// task: Compute the genus (number of handles) of a manifold mesh (uint)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   mesh_vertices: pointer to vertex data, each vertex is a 3D point represented as a float4
//         mesh_indices: pointer to index data, each triangle is represented by 3 indices into vertex array
//         num_vertices: number of vertices in the mesh
//         num_triangles: number of triangles in the mesh
// bounds: num_vertices and num_triangles are non-negative integers
// launch: grid size and block size must be such that all vertices and triangles are processed

extern "C" __global__ void kernel_entry(const float4* mesh_vertices, const int3* mesh_indices, int num_vertices, int num_triangles) {
    int vertex_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_id >= num_vertices) return;

    __shared__ int shared_vertices[16];
    shared_vertices[threadIdx.x] = mesh_vertices[vertex_id].x; // Assuming x is used for some metric
    __syncthreads();

    int handle_count = 0;
    for (int t = blockIdx.y * blockDim.y + threadIdx.y; t < num_triangles; t += blockDim.y * gridDim.y) {
        if (t >= num_triangles) break;

        if ((mesh_indices[t].x == vertex_id || mesh_indices[t].y == vertex_id || mesh_indices[t].z == vertex_id)) {
            handle_count++;
        }
    }

    __syncthreads();
    int local_handle_sum = 0;
    for (int i = 0; i < blockDim.y; ++i) {
        local_handle_sum += shared_vertices[i];
    }
    shared_vertices[0] = local_handle_sum;
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicAdd(&handle_count, shared_vertices[0]);
    }

    __syncthreads();
}
