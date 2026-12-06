// task: Update flow field with pre-computed delta flow (float, u_new = u_old + du)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* u_old, float* du, float* u_new, int width, int height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const long long idx = y * width + x;
    u_new[idx] = u_old[idx] + du[idx]; // Out-of-bounds read
}
