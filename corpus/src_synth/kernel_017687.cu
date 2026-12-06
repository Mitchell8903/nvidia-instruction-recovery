// task: Compute N 3D point cloud non-rigid transformations (spline-based) (float)
// injection_type: waw_data_race

// args:   points: input array of points, n_points: number of points, transform_matrix: output transformation matrix, grid_size: size of the grid, resolution: spatial resolution of the grid, num_transforms: number of transforms to compute
// bounds: n_points > 0, grid_size > 0, resolution > 0, num_transforms > 0
// launch: (num_threads, 1, 1)

#include <cuda_runtime.h>

__device__ float cubic_spline(float t) {
    if (t <= -2.0f) return 0.0f;
    if (t <= -1.0f) return t * t * t / 6.0f + t * t * 5.0f / 6.0f - t / 3.0f - 1.0f / 6.0f;
    if (t <= 0.0f) return t * t * t / 2.0f + t * t * t / 2.0f;
    if (t <= 1.0f) return -t * t * t / 2.0f + t * t * 5.0f / 6.0f - t / 3.0f + 1.0f / 6.0f;
    if (t <= 2.0f) return t * t * t / 6.0f - t * t * 5.0f / 6.0f + t / 3.0f + 1.0f / 6.0f;
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* points, float* transform_matrix, int n_points, int grid_size, float resolution, int num_transforms) {
    int point_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (point_idx >= n_points) return;

    float x = points[point_idx * 3];
    float y = points[point_idx * 3 + 1];
    float z = points[point_idx * 3 + 2];

    for (int i = 0; i < num_transforms; ++i) {
        int transform_offset = i * n_points * 4;
        float* transform = transform_matrix + transform_offset;

        float transformed_x = 0.0f, transformed_y = 0.0f, transformed_z = 0.0f;

        for (int x_idx = -2; x_idx <= 2; ++x_idx) {
            int grid_x = __float2int_rn(x + x_idx * resolution);
            if (grid_x < 0 || grid_x >= grid_size) continue;
            float t_x = fabs(x - (grid_x + 0.5f) * resolution) / resolution;

            for (int y_idx = -2; y_idx <= 2; ++y_idx) {
                int grid_y = __float2int_rn(y + y_idx * resolution);
                if (grid_y < 0 || grid_y >= grid_size) continue;
                float t_y = fabs(y - (grid_y + 0.5f) * resolution) / resolution;

                for (int z_idx = -2; z_idx <= 2; ++z_idx) {
                    int grid_z = __float2int_rn(z + z_idx * resolution);
                    if (grid_z < 0 || grid_z >= grid_size) continue;
                    float t_z = fabs(z - (grid_z + 0.5f) * resolution) / resolution;

                    transformed_x += transform[grid_x + grid_y * grid_size + grid_z * grid_size * grid_size] * cubic_spline(t_x) * cubic_spline(t_y) * cubic_spline(t_z);
                    // Removed atomicAdd and replaced with a non-atomic write
                    points[point_idx * 3 + 0] = transformed_x;
                    transformed_y += transform[grid_x + grid_y * grid_size + grid_z * grid_size * grid_size + n_points] * cubic_spline(t_x) * cubic_spline(t_y) * cubic_spline(t_z);
                    // Removed atomicAdd and replaced with a non-atomic write
                    points[point_idx * 3 + 1] = transformed_y;
                    transformed_z += transform[grid_x + grid_y * grid_size + grid_z * grid_size * grid_size + 2 * n_points] * cubic_spline(t_x) * cubic_spline(t_y) * cubic_spline(t_z);
                    // Removed atomicAdd and replaced with a non-atomic write
                    points[point_idx * 3 + 2] = transformed_z;
                }
            }
        }
    }
}
