// task: Perform region growing on a 2D image (int8)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const int8_t* input,
    int8_t* output,
    int width,
    int height,
    int threshold)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    const int index = y * width + x;
    const int8_t current_value = input[index];

    __shared__ int8_t shared_data[16];
    shared_data[threadIdx.x] = current_value;
    __syncthreads();

    if (threadIdx.x < 8) { // Introduce barrier divergence
        output[index] = (current_value > threshold) ? current_value : 0;
    }
}
