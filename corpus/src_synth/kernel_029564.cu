// task: Compute per-vertex environmental mapping coordinates (float3)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   vertices: input vertex positions as float3 array, n_vertices: number of vertices
// bounds: 0 <= i < n_vertices
// launch: gridDim.x * blockDim.x == n_vertices

__device__ float3 transform_vertex(float3 vertex) {
    // Example transformation: rotate around the Z-axis by pi/4
    float c = cos(M_PI / 8);
    float s = sin(M_PI / 8);
    return make_float3(vertex.x * c - vertex.y * s, vertex.x * s + vertex.y * c, vertex.z);
}

extern "C" __global__ void kernel_entry(float3* vertices, int n_vertices) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_vertices) {
        float3 transformed_vertex = transform_vertex(vertices[i]);
        vertices[i] = transformed_vertex;  // WAW race introduced here
    }
}
