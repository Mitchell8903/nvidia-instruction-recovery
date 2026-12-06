// task: Apply 3D affine transformation to points (double)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   points - input 3D points array, transfo - affine transformation matrix, result - output transformed points array
// bounds: points must be at least size batch_size * num_points * 3
// launch: gridDim.x = (batch_size + blockDim.x - 1) / blockDim.x, blockDim.x > 0

__device__ double dotProduct(const double* vec1, const double* vec2) {
    return vec1[0] * vec2[0] + vec1[1] * vec2[1] + vec1[2] * vec2[2];
}

extern "C" __global__ void kernel_entry(double* points, const double* transfo, double* result, int batch_size, int num_points) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(batch_size * num_points)) {
        int point_idx = idx % num_points;
        double transformed[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                transformed[i] += transfo[point_idx * 12 + j * 4 + i] * points[idx * 3 + j];
            }
            transformed[i] += transfo[point_idx * 12 + 12]; // translation
        }
        result[idx * 3 + 1] = transformed[0]; // Out-of-bounds write: should be result[idx * 3]
    }
}
