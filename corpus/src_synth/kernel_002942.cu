// task: Generate camera rays for thin lens model (float).
// injection_type: divergent_thread

// args:   width: image width in pixels, height: image height in pixels, focal_length: focal length of the lens in pixels, principal_point_x: x-coordinate of the principal point, principal_point_y: y-coordinate of the principal point, sensor_width: width of the sensor in pixels, sensor_height: height of the sensor in pixels
// bounds: width > 0, height > 0, focal_length > 0, sensor_width > 0, sensor_height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(
    const int width,
    const int height,
    const float focal_length,
    const float principal_point_x,
    const float principal_point_y,
    const float sensor_width,
    const float sensor_height,
    float* output_rays
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const float u = ((float)x - principal_point_x) / sensor_width;
    const float v = ((height - 1.0f - (float)y) - principal_point_y) / sensor_height;

    const float ray_direction_x = u * focal_length;
    const float ray_direction_y = v * focal_length;
    const float ray_direction_z = focal_length;

    if (threadIdx.x < blockDim.x) { // Introduce barrier divergence
        __syncthreads();
    }

    output_rays[(y * width + x) * 3] = ray_direction_x;
    output_rays[(y * width + x) * 3 + 1] = ray_direction_y;
    output_rays[(y * width + x) * 3 + 2] = ray_direction_z;
}
