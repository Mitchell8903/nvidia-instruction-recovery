// task: Batch geocoding coordinate conversion (double, affine transform, texture memory lookup).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input_coords, double* output_coords, const double* transform_matrix, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    double x_in = input_coords[idx * 2];
    double y_in = input_coords[idx * 2 + 1];

    __shared__ double s_transform_matrix[9];
    if (threadIdx.x < 9) {
        s_transform_matrix[threadIdx.x] = transform_matrix[threadIdx.x];
    }
    // Removed the syncthreads() here

    double x_out = s_transform_matrix[0] * x_in + s_transform_matrix[1] * y_in + s_transform_matrix[2];
    double y_out = s_transform_matrix[3] * x_in + s_transform_matrix[4] * y_in + s_transform_matrix[5];
    double z_out = s_transform_matrix[6] * x_in + s_transform_matrix[7] * y_in + s_transform_matrix[8];

    output_coords[idx * 2] = x_out;
    output_coords[idx * 2 + 1] = y_out;
}
