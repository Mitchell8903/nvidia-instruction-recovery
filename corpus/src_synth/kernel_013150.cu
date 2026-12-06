// task: Dual Contouring (DC) feature point extraction from a signed distance field (float3)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   sdf_ptr: pointer to signed distance field, size_x: width of SDF, size_y: height of SDF, size_z: depth of SDF, feature_points_ptr: output array for feature points
// bounds: size_x > 0, size_y > 0, size_z > 0
// launch: gridDim.x * blockDim.x >= size_x - 1, gridDim.y * blockDim.y >= size_y - 1, gridDim.z * blockDim.z >= size_z - 1

__device__ float interpolate(float v0, float v1, float t) {
    return v0 + (v1 - v0) * t;
}

__device__ bool isFeaturePoint(float sdf0, float sdf1) {
    return sdf0 * sdf1 <= 0.0f;
}

extern "C" __global__ void kernel_entry(const float* sdf_ptr, const int size_x, const int size_y, const int size_z, float* feature_points_ptr) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x +
                   (blockIdx.y * blockDim.y + threadIdx.y) * size_x +
                   (blockIdx.z * blockDim.z + threadIdx.z) * size_x * size_y;
    if (idx < size_x - 1 && idx >= 0) {
        long long idx_n = idx + 1; // Out-of-bounds write here

        float sdf_x0 = sdf_ptr[idx];
        float sdf_x1 = sdf_ptr[idx_n];

        if (isFeaturePoint(sdf_x0, sdf_x1)) {
            feature_points_ptr[idx] = interpolate(idx, idx_n, sdf_x0 / (sdf_x0 - sdf_x1));
        } else {
            feature_points_ptr[idx] = -1.0f;
        }
    }
}
