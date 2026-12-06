// task: Tensor transpose for half precision
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const short* input,
    short* output,
    int width,
    int height)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx_in = y * width + x;
        const int idx_out = x * height + y;
        output[idx_out] = input[idx_in]; // Removed __syncthreads()
    }
}
