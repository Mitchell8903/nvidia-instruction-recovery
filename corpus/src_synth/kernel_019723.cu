// task: Convert rotation matrix to quaternion (double4).
// injection_type: war_data_race

#include <cuda_runtime.h>

#define PI 3.14159265358979323846

__device__ double4 rotation_matrix_to_quaternion(double4 rotation_matrix) {
    double x, y, z, w;

    double trace = rotation_matrix.x + rotation_matrix.w + rotation_matrix.z - rotation_matrix.y;

    if (trace > 0.0) {
        double s = 2.0 * sqrt(trace);
        w = 0.5 * s;
        x = (rotation_matrix.y + rotation_matrix.z) / s;
        y = (rotation_matrix.z + rotation_matrix.x) / s;
        z = (rotation_matrix.x + rotation_matrix.y) / s;
    } else {
        if (rotation_matrix.x > rotation_matrix.w && rotation_matrix.x > rotation_matrix.z) {
            double s = 2.0 * sqrt(1.0 + rotation_matrix.x - rotation_matrix.w - rotation_matrix.z);
            w = (rotation_matrix.y + rotation_matrix.z) / s;
            x = 0.5 * s;
            y = (rotation_matrix.x + rotation_matrix.y) / s;
            z = (rotation_matrix.x + rotation_matrix.z) / s;
        } else if (rotation_matrix.w > rotation_matrix.x && rotation_matrix.w > rotation_matrix.z) {
            double s = 2.0 * sqrt(1.0 + rotation_matrix.w - rotation_matrix.x - rotation_matrix.z);
            w = (rotation_matrix.z - rotation_matrix.y) / s;
            x = (rotation_matrix.x + rotation_matrix.w) / s;
            y = 0.5 * s;
            z = (rotation_matrix.y + rotation_matrix.z) / s;
        } else {
            double s = 2.0 * sqrt(1.0 + rotation_matrix.z - rotation_matrix.x - rotation_matrix.w);
            w = (rotation_matrix.x - rotation_matrix.y) / s;
            x = (rotation_matrix.y + rotation_matrix.z) / s;
            y = (rotation_matrix.z - rotation_matrix.w) / s;
            z = 0.5 * s;
        }
    }

    return make_double4(x, y, z, w);
}

extern "C" __global__ void kernel_entry(double* rotation_matrices, double* quaternions, int num_matrices) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_matrices) {
        double4 rotation_matrix = make_double4(rotation_matrices[idx * 16],
                                               rotation_matrices[idx * 16 + 1],
                                               rotation_matrices[idx * 16 + 2],
                                               rotation_matrices[idx * 16 + 3]);
        double4 quaternion = rotation_matrix_to_quaternion(rotation_matrix);
        quaternions[idx * 4] = quaternion.w; // Swap read and write
        quaternions[idx * 4 + 1] = quaternion.x;
        quaternions[idx * 4 + 2] = quaternion.y;
        quaternions[idx * 4 + 3] = quaternion.z;
    }
}
