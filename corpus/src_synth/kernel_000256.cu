// task: Matrix fill with random values (normal distribution) float
// injection_type: raw_data_race

#include <cuda_runtime.h>
#include <curand_kernel.h>

extern "C" __global__ void kernel_entry(float* output, int width, int height)
{
    curandState state;
    curand_init(clock64(), blockIdx.x * blockDim.x + threadIdx.x, 0, &state);

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        output[row * width + col] = curand_normal(&state);
    }
}
