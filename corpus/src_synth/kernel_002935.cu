// task: Generate primary rays for a light probe (float3 probe_position, float3 probe_direction, float3 output_ray).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   probe_position - position of the light probe in world space (float3)
// bounds: none
// launch: grid-stride loop over output_ray with each thread producing a single ray

extern "C" __global__ void kernel_entry(float3* probe_positions, float3* probe_directions, float3* output_rays) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < gridDim.x * blockDim.x) {
        float3 probe_position = probe_positions[idx];
        float3 probe_direction = probe_directions[idx];
        
        // Ensure valid direction vector
        if (probe_direction.x == 0.0f && probe_direction.y == 0.0f && probe_direction.z == 0.0f) {
            output_rays[idx] = make_float3(0.0f, 0.0f, 0.0f);
            return;
        }
        
        // Normalize direction vector
        float length = sqrtf(probe_direction.x * probe_direction.x + 
                             probe_direction.y * probe_direction.y + 
                             probe_direction.z * probe_direction.z);
        
        output_rays[idx] = make_float3(probe_direction.x / length, 
                                      probe_direction.y / length, 
                                      probe_direction.z / length);
    }
}
