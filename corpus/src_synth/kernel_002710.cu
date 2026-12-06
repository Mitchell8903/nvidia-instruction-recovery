// task: Generate rays for light transport simulation (float4 current_pos, float4 current_dir, float wavelength).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   current_pos - position of the current ray origin
// bounds: none
// launch: grid-stride loop over all threads, each thread generates one ray

__device__ float4 generate_ray(float4 pos, float4 dir) {
    return make_float4(pos.x + dir.x, pos.y + dir.y, pos.z + dir.z, 1.0f);
}

extern "C" __global__ void kernel_entry(float4* rays, float4 current_pos, float4 current_dir, float wavelength) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return; // bounds check

    rays[idx] = generate_ray(current_pos, current_dir); // WAR vulnerability introduced here
}
