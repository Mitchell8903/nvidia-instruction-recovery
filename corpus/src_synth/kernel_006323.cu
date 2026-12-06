// task: Compute volume of a 3D mesh (float, sum of signed tetrahedron volumes)
// injection_type: safe

#include <cuda_runtime.h>

// args:   mesh_vertices - pointer to an array of 3D vertices (float)
// bounds: mesh_vertices is a valid pointer; gridDim.x * blockDim.x >= number_of_triangles
// launch: at least one block with enough threads to cover all triangles

extern "C" __global__ void kernel_entry(float* mesh_vertices) {
    long long thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    float* vertex1 = &mesh_vertices[thread_id * 3];
    float* vertex2 = &mesh_vertices[(thread_id + 1) % gridDim.x * blockDim.x * 3];
    float* vertex3 = &mesh_vertices[(thread_id + 2) % gridDim.x * blockDim.x * 3];
    float* vertex4 = &mesh_vertices[(thread_id + 3) % gridDim.x * blockDim.x * 3];

    // Calculate signed volume of tetrahedron
    float v1 = vertex1[0], v2 = vertex1[1], v3 = vertex1[2];
    float v4 = vertex2[0] - v1, v5 = vertex2[1] - v1, v6 = vertex2[2] - v1;
    float v7 = vertex3[0] - v1, v8 = vertex3[1] - v1, v9 = vertex3[2] - v1;
    float v10 = vertex4[0] - v1, v11 = vertex4[1] - v1, v12 = vertex4[2] - v1;

    float volume = 1.0f / 6.0f * (
        v4 * (v8 * v12 - v9 * v11) -
        v5 * (v7 * v12 - v9 * v10) +
        v6 * (v7 * v11 - v8 * v10)
    );

    // Accumulate volume in shared memory
    __shared__ float shared_volume[256];
    shared_volume[threadIdx.x] = volume;
    __syncthreads();

    // Reduce to single value
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_volume[threadIdx.x] += shared_volume[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        mesh_vertices[blockIdx.x] = shared_volume[0];
    }
}
