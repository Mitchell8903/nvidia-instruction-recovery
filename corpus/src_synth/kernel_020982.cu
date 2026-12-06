// task: Coordinate transformation for 2D points (rotation + translation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_points: pointer to device array of floats representing (x, y) pairs
//         num_points: number of (x, y) pairs
//         rotation_angle: angle of rotation in radians
//         translation_x: x-component of the translation vector
//         translation_y: y-component of the translation vector
// bounds: input_points points to a valid array with at least num_points elements
// launch: gridDim.x * blockDim.x >= num_points

__device__ float2 rotate(float2 point, float rotation_angle) {
    float cos_theta = __cosf(rotation_angle);
    float sin_theta = __sinf(rotation_angle);
    return make_float2(point.x * cos_theta - point.y * sin_theta,
                        point.x * sin_theta + point.y * cos_theta);
}

extern "C" __global__ void kernel_entry(float* input_points, float* output_points, int num_points, float rotation_angle, float translation_x, float translation_y) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(num_points)) return;

    float2 point = make_float2(input_points[idx * 2], input_points[idx * 2 + 1]);
    point = rotate(point, rotation_angle);
    output_points[idx * 2] = point.x + translation_x; // oob read here
    output_points[idx * 2 + 1] = point.y + translation_y;
}
