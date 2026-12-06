// task: Combine direct and indirect illumination contributions (float3 direct_color, float3 indirect_color, float3 final_color).
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float3 add_colors(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

extern "C" __global__ void kernel_entry(float3 *direct_color, float3 *indirect_color, float3 *final_color, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    final_color[idx] = add_colors(direct_color[idx], indirect_color[idx]);
}
