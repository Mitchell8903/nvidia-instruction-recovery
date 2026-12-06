// task: Voxelization of a triangle mesh into a binary volume (float3 to int8)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vertices - 3 * num_vertices, indices - 3 * num_triangles, output - grid_size^3
// bounds: vertices and indices are valid pointers; grid_size is positive
// launch: threads per block = (16, 16, 1)
extern "C" __global__ void kernel_entry(float* vertices, int* indices, unsigned char* output, int num_vertices, int num_triangles, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size * grid_size * grid_size) return;

    float x = idx % grid_size;
    float y = (idx / grid_size) % grid_size;
    float z = idx / (grid_size * grid_size);

    int i0, i1, i2;
    i0 = indices[idx];
    i1 = indices[idx + num_triangles];
    i2 = indices[idx + 2 * num_triangles];

    float3 v0 = {vertices[i0], vertices[i0 + 1], vertices[i0 + 2]};
    float3 v1 = {vertices[i1], vertices[i1 + 1], vertices[i1 + 2]};
    float3 v2 = {vertices[i2], vertices[i2 + 1], vertices[i2 + 2]};

    int sign = 0;
    for (int i = 0; i < num_triangles; ++i) {
        float3 v = {vertices[indices[idx + i]], vertices[indices[idx + i] + 1], vertices[indices[idx + i] + 2]};
        float3 e0 = make_float3(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
        float3 e1 = make_float3(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z);
        float3 e2 = make_float3(x - v0.x, y - v0.y, z - v0.z);

        float det = e0.x * (e1.y * e2.z - e1.z * e2.y) -
                   e0.y * (e1.x * e2.z - e1.z * e2.x) +
                   e0.z * (e1.x * e2.y - e1.y * e2.x);

        if (det < 0) sign = 1;
    }

    __syncthreads(); // Introduce barrier divergence
    output[idx] = sign ? 1 : 0;
}
