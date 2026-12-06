// task: Apply external forces to a deformable mesh (float, global memory for vertex data)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vertices - pointer to array of floats representing the vertices of the mesh
// bounds: vertices is a non-empty array with size multiple of 3
// launch: block size must be at least 256

extern "C" __global__ void kernel_entry(float* vertices, const float* external_forces, int num_vertices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_vertices) return;

    // Accessing individual components of the vertex
    long long x_idx = idx * 3;
    long long y_idx = x_idx + 1;
    long long z_idx = x_idx + 2;

    // Bounds check for accessing external forces array
    if (idx >= num_vertices) return;

    // Adding external force to each vertex component
    vertices[x_idx] += external_forces[idx];
    __syncthreads(); // Missing barrier here
    vertices[y_idx] += external_forces[num_vertices + idx];
    vertices[z_idx] += external_forces[2 * num_vertices + idx];
}
