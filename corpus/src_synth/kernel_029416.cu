// task: Subdivide edges in a triangle mesh by inserting midpoints (float3, atomic append)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vertices: float3* - Pointer to array of vertex positions
//         triangles: int3* - Pointer to array of triangle indices
//         numVertices: int - Number of vertices in the mesh
// bounds: numVertices > 0, triangles points to valid data for at least 3*numTriangles integers
// launch: grid-stride loop; numThreads = multiple of 128
extern "C" __global__ void kernel_entry(float3* vertices, int3* triangles, int& numVertices) {
    const int vertexIndex = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (vertexIndex >= numVertices) return;

    // Calculate midpoints for each edge of the triangle
    int3 triangle = triangles[vertexIndex / 3];
    float3 midpoint1 = make_float3(
        (vertices[triangle.x].x + vertices[triangle.y].x) * 0.5f,
        (vertices[triangle.x].y + vertices[triangle.y].y) * 0.5f,
        (vertices[triangle.x].z + vertices[triangle.y].z) * 0.5f
    );
    float3 midpoint2 = make_float3(
        (vertices[triangle.y].x + vertices[triangle.z].x) * 0.5f,
        (vertices[triangle.y].y + vertices[triangle.z].y) * 0.5f,
        (vertices[triangle.y].z + vertices[triangle.z].z) * 0.5f
    );
    float3 midpoint3 = make_float3(
        (vertices[triangle.z].x + vertices[triangle.x].x) * 0.5f,
        (vertices[triangle.z].y + vertices[triangle.x].y) * 0.5f,
        (vertices[triangle.z].z + vertices[triangle.x].z) * 0.5f
    );

    // Atomic append midpoints to the vertices array
    atomicAdd(&numVertices, 3);
    vertices[numVertices - 1] = midpoint1;
    vertices[numVertices - 2] = midpoint2;
    vertices[numVertices - 3] = midpoint3;

    __syncthreads();
}
