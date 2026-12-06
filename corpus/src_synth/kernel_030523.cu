// task: CEM mesh smoothing using Laplacian (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   mesh_data - pointer to input float mesh data, num_vertices - number of vertices in the mesh, num_faces - number of faces in the mesh
// bounds: num_vertices > 0, num_faces > 0
// launch: gridDim.x * blockDim.x >= num_vertices, blockDim.x is a power of two

__device__ void laplacian(float* mesh_data, int num_vertices) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_vertices) return;

    float sum = 0.0f;
    for (int i = 0; i < 3; ++i) {
        sum += mesh_data[idx * 3 + i];
    }

    // Missing __syncthreads() here
    mesh_data[idx * 3] = sum / 3.0f;
}

extern "C" __global__ void kernel_entry(float* mesh_data, int num_vertices, int num_faces) {
    laplacian(mesh_data, num_vertices);
}
