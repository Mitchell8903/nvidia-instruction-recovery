// task: Compute quadric error metrics (QEM) for each float3 vertex (float6x6)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* vertices, float* qem_results, int num_vertices) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vertices) return;

    // Extract vertex and compute QEM
    float3 v = {vertices[idx * 6], vertices[idx * 6 + 1], vertices[idx * 6 + 2]};
    float qem_x = vertices[idx * 6 + 3] * v.x * v.x + 
                  vertices[idx * 6 + 4] * v.y * v.y +
                  vertices[idx * 6 + 5] * v.z * v.z;
    float qem_y = vertices[idx * 6 + 3] * v.x * v.y + 
                  vertices[idx * 6 + 4] * v.y * v.z +
                  vertices[idx * 6 + 5] * v.z * v.x;
    float qem_z = vertices[idx * 6 + 3] * v.x * v.z + 
                  vertices[idx * 6 + 4] * v.y * v.z +
                  vertices[idx * 6 + 5] * v.z * v.y;

    // Store result
    __syncthreads(); // Ensure all reads complete before writes begin
    qem_results[idx] = qem_x + qem_y + qem_z;
}
