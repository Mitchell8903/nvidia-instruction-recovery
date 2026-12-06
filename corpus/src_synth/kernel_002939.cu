// task: Generate camera rays for perspective projection (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float *in_camera_params, // [camera position, camera direction, up vector, right vector]
    const float *in_image_dims,    // [width, height]
    float *out_rays)                // [output rays as (origin, direction)]
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= static_cast<int>(in_image_dims[0]) || y >= static_cast<int>(in_image_dims[1]))
        return;

    float image_width = in_image_dims[0];
    float image_height = in_image_dims[1];

    // Calculate normalized device coordinates
    float ndc_x = (2.0f * x - image_width + 1.0f) / image_width;
    float ndc_y = (image_height - 2.0f * y - 1.0f) / image_height;

    // Perspective division to get ray direction
    float ray_direction_x = ndc_x * in_camera_params[3];
    float ray_direction_y = ndc_y * in_camera_params[3];
    float ray_direction_z = -in_camera_params[3]; // Z is negative for perspective projection

    // Ray origin is camera position
    float ray_origin_x = in_camera_params[0];
    float ray_origin_y = in_camera_params[1];
    float ray_origin_z = in_camera_params[2];

    // Store ray as (origin, direction)
    int index = y * static_cast<int>(in_image_dims[0]) + x;
    out_rays[index * 6] = ray_origin_x; // Race condition here
    out_rays[index * 6 + 1] = ray_origin_y;
    out_rays[index * 6 + 2] = ray_origin_z;
    out_rays[index * 6 + 3] = ray_direction_x;
    out_rays[index * 6 + 4] = ray_direction_y;
    out_rays[index * 6 + 5] = ray_direction_z;
}
