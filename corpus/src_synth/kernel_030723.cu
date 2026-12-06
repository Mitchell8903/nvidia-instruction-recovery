// task: Ray Tracing 3D sound power calculation for each ray (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* sound_power,     // [out] sound power per ray
    const float* positions, // [in]  ray origins (x,y,z)
    const float* directions,// [in]  ray directions (x,y,z)
    const int*   counts,     // [in]  number of rays per block
    const int    num_rays)   // [in]  total number of rays
{
    const int ray_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ray_idx >= num_rays) return;

    const int offset = ray_idx * 3;
    float x = positions[offset];
    float y = positions[offset + 1];
    float z = positions[offset + 2];

    float sound_power_per_ray = 0.0f;
    for (int i = 0; i < counts[ray_idx]; ++i)
    {
        float dx = directions[i * 3] - x;
        float dy = directions[i * 3 + 1] - y;
        float dz = directions[i * 3 + 2] - z;
        float distance_squared = dx * dx + dy * dy + dz * dz;

        if (distance_squared > 0.0f)
        {
            sound_power_per_ray += 1.0f / distance_squared;
        }
    }

    // Removed __syncthreads() to introduce raw_data_race
    // __syncthreads();

    sound_power[ray_idx] = sound_power_per_ray;
}
