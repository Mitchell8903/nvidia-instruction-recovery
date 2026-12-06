// task: Compute per-vertex average UV coordinates from adjacent faces (float2)
// injection_type: safe

#include <cuda_runtime.h>

// args:   uv_coords: input vertex UV coordinates (float2)
// bounds: num_vertices > 0, num_faces * 3 == num_edges, indices are within [0, num_vertices - 1]
// launch: grid-stride loop over vertices

__device__ float2 avg_uv(float2* __restrict__ uv_coords, int* __restrict__ indices, int vertex_index) {
    float2 sum = make_float2(0.0f, 0.0f);
    int count = 0;
    for (int i = vertex_index * 3; i < (vertex_index + 1) * 3; ++i) {
        int index = indices[i];
        sum.x += uv_coords[index].x;
        sum.y += uv_coords[index].y;
        count++;
    }
    return make_float2(sum.x / count, sum.y / count);
}

extern "C" __global__ void kernel_entry(float2* __restrict__ avg_uvs, float2* __restrict__ uv_coords, int* __restrict__ indices, int num_vertices) {
    int vertex_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_index < num_vertices) {
        avg_uvs[vertex_index] = avg_uv(uv_coords, indices, vertex_index);
    }
}
