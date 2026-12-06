// task: Compute per-vertex texture importance for level-of-detail blending (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   vertices: input vertex positions, texture_coords: input texture coordinates, num_vertices: number of vertices
// bounds: 0 <= i < num_vertices for all accesses to vertices and texture_coords
// launch: gridDim.x * blockDim.x >= num_vertices

extern "C" __global__ void kernel_entry(float* vertices, float* texture_coords, float* output, int num_vertices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= num_vertices) {  // Introduce out-of-bounds write by removing the bounds check
        float x1 = vertices[idx * 3];
        float y1 = vertices[idx * 3 + 1];
        float z1 = vertices[idx * 3 + 2];
        
        float u1 = texture_coords[idx * 2];
        float v1 = texture_coords[idx * 2 + 1];
        
        // Compute some example importance (distance from origin for simplicity)
        float importance = x1 * x1 + y1 * y1 + z1 * z1;
        
        output[idx] = importance;  // Write into the element one past the allocated range
    }
}
