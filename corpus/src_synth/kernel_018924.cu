// task: Compute Iy_squared (float, Iy*Iy)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* Iy, float* Iy_squared, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = y * static_cast<long long>(width) + x;

    Iy_squared[idx] = Iy[idx + 1]; // OOB read
}
