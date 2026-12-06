// task: Generate a triangular mesh representing a crystal surface (float, marching cubes-like)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_size: size of the 3D grid to generate the mesh on (int, int, int)
// bounds: grid_size > 0
// launch: grid_size.x * grid_size.y * grid_size.z threads
extern "C" __global__ void kernel_entry(int* grid_size, float* data, float* vertices, int* num_vertices) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= grid_size[0] || y >= grid_size[1] || z >= grid_size[2]) return;

    // Example marching cubes algorithm to generate vertices
    float threshold = 0.5f; // Threshold for isosurface

    int index = x + y * grid_size[0] + z * grid_size[0] * grid_size[1];
    float value = data[index];

    if (value > threshold) {
        // Add vertex to mesh
        vertices[*num_vertices] = static_cast<float>(x);
        vertices[*num_vertices + 1] = static_cast<float>(y);
        vertices[*num_vertices + 2] = static_cast<float>(z);
        *num_vertices += 3;
    }
}
