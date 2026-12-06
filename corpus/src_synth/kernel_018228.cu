// task: Compute 3D SIFT-like descriptor (float32, volumetric gradient histogram)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width,
    int height,
    int depth
) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;
    const long long z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    const float dx = input[(z * height + y) * width + x + 1] - input[(z * height + y) * width + x];
    const float dy = input[(z * height + y + 1) * width + x] - input[(z * height + y) * width + x];
    const float dz = input[((z + 1) * height + y) * width + x] - input[(z * height + y) * width + x];

    const float norm = sqrtf(dx * dx + dy * dy + dz * dz);
    if (norm == 0.0f) return;

    const float grad_x = dx / norm;
    const float grad_y = dy / norm;
    const float grad_z = dz / norm;

    const int bin_x = __float2int_rn(grad_x * width / 2.0f + width / 2.0f);
    const int bin_y = __float2int_rn(grad_y * height / 2.0f + height / 2.0f);
    const int bin_z = __float2int_rn(grad_z * depth / 2.0f + depth / 2.0f);

    if (bin_x < 0 || bin_x >= width || bin_y < 0 || bin_y >= height || bin_z < 0 || bin_z >= depth) return;

    atomicAdd(&output[bin_z * height * width + bin_y * width + bin_x], norm);
}
