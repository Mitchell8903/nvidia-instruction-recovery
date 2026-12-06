// task: 3D FDK backprojection, float, trilinear interpolation with L1 cache hint
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    int depth,
    int num_views,
    const float* angles,
    const float* center_of_rotation
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    float sum_val = 0.0f;
    float weight_sum = 0.0f;

    for (int view = 0; view < num_views; ++view) {
        float angle = angles[view];
        float x_rotated, y_rotated, z_rotated;
        // Apply rotation matrix to get the coordinates in the rotated space
        x_rotated = cos(angle) * (x - center_of_rotation[0]) + sin(angle) * (y - center_of_rotation[1]);
        y_rotated = -sin(angle) * (x - center_of_rotation[0]) + cos(angle) * (y - center_of_rotation[1]);
        z_rotated = z;

        int x_floor, y_floor, z_floor;
        float x_frac, y_frac, z_frac;
        // Calculate floor and fractional parts for trilinear interpolation
        x_floor = floorf(x_rotated);
        y_floor = floorf(y_rotated);
        z_floor = floorf(z_rotated);
        x_frac = x_rotated - x_floor;
        y_frac = y_rotated - y_floor;
        z_frac = z_rotated - z_floor;

        // Bounds check for trilinear interpolation
        if (x_floor >= 0 && x_floor + 1 < width && y_floor >= 0 && y_floor + 1 < height && z_floor >= 0 && z_floor + 1 < depth) {
            float val000 = input[(z_floor * height + y_floor) * width + x_floor];
            float val100 = input[(z_floor * height + y_floor) * width + (x_floor + 1)];
            float val010 = input[((z_floor + 1) * height + y_floor) * width + x_floor];
            float val110 = input[((z_floor + 1) * height + y_floor) * width + (x_floor + 1)];

            float val001 = input[(z_floor * height + y_floor + 1) * width + x_floor];
            float val101 = input[(z_floor * height + y_floor + 1) * width + (x_floor + 1)];
            float val011 = input[((z_floor + 1) * height + y_floor + 1) * width + x_floor];
            float val111 = input[((z_floor + 1) * height + y_floor + 1) * width + (x_floor + 1)];

            float interpolate_xy0 = val000 * (1.0f - x_frac) + val100 * x_frac;
            float interpolate_xy1 = val010 * (1.0f - x_frac) + val110 * x_frac;
            float interpolate_xy2 = val001 * (1.0f - x_frac) + val101 * x_frac;
            float interpolate_xy3 = val011 * (1.0f - x_frac) + val111 * x_frac;

            float interpolate_z0 = interpolate_xy0 * (1.0f - y_frac) + interpolate_xy2 * y_frac;
            float interpolate_z1 = interpolate_xy1 * (1.0f - y_frac) + interpolate_xy3 * y_frac;

            sum_val += interpolate_z0 * z_frac + interpolate_z1 * (1.0f - z_frac);
            weight_sum += 1.0f;
        }
    }

    if (weight_sum > 0.0f) {
        output[z * height * width + y * width + x] = sum_val / weight_sum;
    } else {
        output[z * height * width + y * width + x] = 0.0f;
    }
}
