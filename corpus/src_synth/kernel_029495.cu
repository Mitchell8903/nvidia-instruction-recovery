// task: Compute the spatial hash (uint) for each float3 vertex
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   vertices: input array of float3 vertices; num_vertices: number of vertices; cell_size: size of each cell in the grid; output: output array for spatial hash values
// bounds: num_vertices > 0, cell_size > 0
// launch: N = ceil(num_vertices / blockDim.x), Bx = blockDim.x

extern "C" __global__ void kernel_entry(float3* vertices, int num_vertices, float cell_size, unsigned int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vertices) return;

    float x = vertices[idx].x / cell_size;
    float y = vertices[idx].y / cell_size;
    float z = vertices[idx].z / cell_size;

    int hash_x = static_cast<int>(floor(x));
    int hash_y = static_cast<int>(floor(y));
    int hash_z = static_cast<int>(floor(z));

    unsigned int hash_value = (hash_x << 16) | (hash_y << 8) | hash_z;

    output[idx + 1] = hash_value; // Out-of-bounds read
}
