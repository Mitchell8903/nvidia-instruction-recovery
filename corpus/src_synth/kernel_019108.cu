// task: Compute gradient orientation (atan2(Iy,Ix), float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* grad_out, const float* ix, const float* iy, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const long long idx = static_cast<long long>(y) * width + x;

    const float ix_val = ix[idx];
    const float iy_val = iy[idx];

    grad_out[idx] = atan2(iy_val, ix_val);
}
