// task: Offset mesh vertices along their normals (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float3 add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ float3 mul(float3 a, float b) {
    return make_float3(a.x * b, a.y * b, a.z * b);
}

extern "C" __global__ void kernel_entry(
    const float* vertices_in,
    const float* normals,
    float* vertices_out,
    float offset,
    int num_vertices)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_vertices) {
        return;
    }

    float3 v = make_float3(vertices_in[idx * 3], vertices_in[idx * 3 + 1], vertices_in[idx * 3 + 2]);
    float3 n = make_float3(normals[idx * 3], normals[idx * 3 + 1], normals[idx * 3 + 2]);

    float3 offset_vec = mul(n, offset);
    float3 v_new = add(v, offset_vec);

    vertices_out[idx * 3]     = v_new.x;
    vertices_out[idx * 3 + 1] = v_new.y;
    vertices_out[idx * 3 + 2] = v_new.z;

    // Removed __syncthreads()
}
