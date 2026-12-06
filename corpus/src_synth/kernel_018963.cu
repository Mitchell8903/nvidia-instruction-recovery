// task: Compute Iy_squared (double, Iy*Iy)
// injection_type: safe

#include <cuda_runtime.h>

__device__ double square(double value) {
    return value * value;
}

extern "C" __global__ void kernel_entry(double* output, const double* input, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * static_cast<long long>(width) + x;
    double Iy_squared = square(input[index]);

    output[index] = Iy_squared;
}
