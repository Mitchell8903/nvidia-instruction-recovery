// task: Compute 3D volume gradient vector field (float to float3)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* in_volume, float3* out_gradients) {
    const int width = gridDim.x * blockDim.x;
    const int height = gridDim.y * blockDim.y;
    const int depth = gridDim.z * blockDim.z;

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    const long long idx = ((long long)z * height + y) * width + x;

    float3 grad;
    grad.x = 0.0f;
    grad.y = 0.0f;
    grad.z = 0.0f;

    if (x > 0) grad.x += in_volume[idx - 1] - in_volume[idx];
    else grad.x -= in_volume[idx];

    if (y > 0) grad.y += in_volume[idx - width] - in_volume[idx];
    else grad.y -= in_volume[idx];

    if (z > 0) grad.z += in_volume[idx - width * height] - in_volume[idx];
    else grad.z -= in_volume[idx];

    out_gradients[idx] = grad;
}
