// task: Generate camera rays for a fisheye lens (float2 pixel_coord, float fov_angle, float3 output_direction).
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float3 fisheye_ray_direction(float2 pixel, float fov_angle) {
    float x = pixel.x;
    float y = pixel.y;
    float r_squared = x * x + y * y;
    if (r_squared > 1.0f) return make_float3(0.0f, 0.0f, 0.0f);

    float theta = atan2(y, x);
    float phi = acos(1.0f - r_squared);
    float new_phi = fov_angle * sqrt(phi);

    float3 direction;
    direction.x = sin(new_phi) * cos(theta);
    direction.y = sin(new_phi) * sin(theta);
    direction.z = cos(new_phi);

    return direction;
}

extern "C" __global__ void kernel_entry(float2* pixel_coords, float fov_angle, float3* output_directions) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int width = gridDim.x * blockDim.x;

    if (idx >= width * blockDim.y) return;

    int row = idx / width;
    int col = idx % width;

    float2 pixel_coord = pixel_coords[row * width + col];
    output_directions[(row * width + col) + 1] = fisheye_ray_direction(pixel_coord, fov_angle); // OOB write
}
