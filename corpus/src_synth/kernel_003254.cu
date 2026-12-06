// task: Generate rays for a specific camera lens model (double3)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   camera_center: double3 - coordinates of the camera center
//         focal_length: double - focal length of the lens
//         resolution_x: int - horizontal resolution of the image
//         resolution_y: int - vertical resolution of the image
// bounds: resolution_x > 0, resolution_y > 0
// launch: one block per pixel, grid size (resolution_x, resolution_y)
extern "C" __global__ void kernel_entry(const double3* camera_center, const double& focal_length, const int resolution_x, const int resolution_y) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    // if (x >= resolution_x || y >= resolution_y) { // Original bounds check
    if (x > resolution_x || y > resolution_y) { // Modified bounds check to introduce out-of-bounds read
        return;
    }

    // Calculate normalized coordinates
    double u = (2.0 * static_cast<double>(x) / static_cast<double>(resolution_x)) - 1.0;
    double v = (2.0 * static_cast<double>(y) / static_cast<double>(resolution_y)) - 1.0;

    // Calculate ray direction
    double3 ray_direction = make_double3(u, v, -1.0); // Assuming camera is looking along the negative z-axis

    // Normalize ray direction
    const double length = sqrt(ray_direction.x * ray_direction.x + ray_direction.y * ray_direction.y + ray_direction.z * ray_direction.z);
    ray_direction.x /= length;
    ray_direction.y /= length;
    ray_direction.z /= length;

    // Calculate ray origin (camera center)
    double3 ray_origin = *camera_center; // Out-of-bounds read if x == resolution_x or y == resolution_y

    // Optionally, you can pass the ray information to another kernel or use it here
}
