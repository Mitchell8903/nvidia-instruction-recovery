// task: Interpolate float3 vertex positions based on two source meshes
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float a, float b, float t) {
    return (1 - t) * a + t * b;
}

extern "C" __global__ void kernel_entry(
    const float* src_mesh0,
    const float* src_mesh1,
    float* dst_mesh,
    int num_vertices,
    float interpolation_factor
) {
    long long vertex_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (vertex_id < num_vertices) {
        float3 pos0;
        float3 pos1;
        float3 pos_out;

        // Load positions from source meshes
        pos0.x = src_mesh0[vertex_id * 3];
        pos0.y = src_mesh0[vertex_id * 3 + 1];
        pos0.z = src_mesh0[vertex_id * 3 + 2];

        pos1.x = src_mesh1[vertex_id * 3];
        pos1.y = src_mesh1[vertex_id * 3 + 1];
        pos1.z = src_mesh1[vertex_id * 3 + 2];

        // Interpolate positions
        pos_out.x = interpolate(pos0.x, pos1.x, interpolation_factor);
        pos_out.y = interpolate(pos0.y, pos1.y, interpolation_factor);
        pos_out.z = interpolate(pos0.z, pos1.z, interpolation_factor);

        // Store the interpolated position in destination mesh (missing __syncthreads())
        dst_mesh[vertex_id * 3] = pos_out.x;
        dst_mesh[vertex_id * 3 + 1] = pos_out.y;
        dst_mesh[vertex_id * 3 + 2] = pos_out.z;
    }
}
