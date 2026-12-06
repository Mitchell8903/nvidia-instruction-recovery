// task: Sample rate reduction (int16, downsampling with nearest neighbor)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const short* input, int input_width, int input_height, short* output, int output_width, int output_height) {
    const long long x = blockIdx.x * blockDim.x + threadIdx.x;
    const long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < output_width && y < output_height) {
        const long long input_x = x * input_width / output_width;
        const long long input_y = y * input_height / output_height;

        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[y * output_width + x] = input[input_y * input_width + input_x];
    }
}
