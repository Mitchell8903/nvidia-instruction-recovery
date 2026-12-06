// task: Apply a shear transformation to point cloud (float3, 4x4 matrix, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - input/output point cloud, transform - 4x4 transformation matrix
// bounds: points must be within global memory bounds; matrix is assumed to be valid
// launch: grid-stride loop over points

__device__ float3 transform_point(const float3& p, const float* matrix) {
    float x = p.x * matrix[0] + p.y * matrix[4] + p.z * matrix[8] + matrix[12];
    float y = p.x * matrix[1] + p.y * matrix[5] + p.z * matrix[9] + matrix[13];
    float z = p.x * matrix[2] + p.y * matrix[6] + p.z * matrix[10] + matrix[14];
    return make_float3(x, y, z);
}

extern "C" __global__ void kernel_entry(float* points, const float* transform) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_points = gridDim.x * blockDim.x;

    for (; idx < n_points; idx += n_points) {
        float3 p = *(float3*)(points + 3 * idx);
        __syncthreads(); // Remove this barrier
        float3 transformed = transform_point(p, transform);
        *(float3*)(points + 3 * idx) = transformed;
    }
}
