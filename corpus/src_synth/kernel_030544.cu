// task: CEM update fields based on permeability (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* permeability, float* field, int width, int height) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const long long linear_idx = idy * static_cast<long long>(width) + idx;
    field[linear_idx] *= permeability[linear_idx + 1]; // Out-of-bounds read
}
