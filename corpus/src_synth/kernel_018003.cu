// task: Compute Sobel direction (int16, texture memory, linear interpolation)
// injection_type: raw_data_race

#include <cuda_runtime.h>

#define X_TEXTURE 0
#define Y_TEXTURE 1

extern "C" __global__ void kernel_entry(
    const short* input,
    float* output,
    int width,
    int height,
    float* x_sobel,
    float* y_sobel,
    float* directions)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ short x_shared[16];
    __shared__ short y_shared[16];

    x_shared[threadIdx.x] = input[(idy * width + idx - 1) % width];
    // Removed __syncthreads()

    float dx = (x_shared[threadIdx.x] - input[(idy * width + idx - 1) % width]);
    float dy = (y_shared[threadIdx.x] - input[(idy * width + idx - 1) % width]);

    float direction = atan2f(dy, dx);
    directions[idy * width + idx] = direction;
}
