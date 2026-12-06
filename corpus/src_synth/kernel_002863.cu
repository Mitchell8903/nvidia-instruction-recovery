// task: Compute sky model luminance (float3 sun_direction, float turbidity, float3 output_luminance).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float computeLuminance(float cos_theta) {
    return 0.265 + 0.478 * powf(cos_theta, 1.5f) - 0.329 * powf(cos_theta, 3.5f);
}

extern "C" __global__ void kernel_entry(
    const float sun_direction_x,
    const float sun_direction_y,
    const float sun_direction_z,
    const float turbidity,
    float* output_luminance) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Normalize sun direction vector
    float sun_length = sqrtf(sun_direction_x * sun_direction_x +
                             sun_direction_y * sun_direction_y +
                             sun_direction_z * sun_direction_z);
    float3 normalized_sun_direction = {sun_direction_x / sun_length,
                                       sun_direction_y / sun_length,
                                       sun_direction_z / sun_length};
    
    // Compute cosine of the angle between sun direction and normal
    float cos_theta = -normalized_sun_direction.y; // Assuming normal is (0, 1, 0)
    
    // Compute luminance
    float luminance = computeLuminance(cos_theta);
    
    if (idx <= blockDim.x * gridDim.x) {
        output_luminance[idx] = luminance;
    }
}
