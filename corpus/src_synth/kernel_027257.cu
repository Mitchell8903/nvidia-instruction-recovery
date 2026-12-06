// task: Perform 2D Inverse Haar Wavelet Transform (float, one level, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input data in global memory, output: output data in global memory, width: width of the image, height: height of the image
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16, gridDim.y = (height + 15) / 16, blockDim.y = 16

__device__ void ihaart_step(float *data, int stride, int offset) {
    __shared__ float s_data[32];
    int idx = threadIdx.x;
    if (idx < 16) {
        s_data[idx] = data[offset + idx];
        s_data[idx + 16] = data[offset + idx + stride];
    }
    __syncthreads();

    for (int step = 8; step > 0; step /= 2) {
        if (idx < step) {
            float temp = s_data[idx];
            s_data[idx] += s_data[idx + step]; // WAW race here: multiple threads write to the same memory address
            s_data[idx + step] -= temp;
        }
        __syncthreads();
    }

    data[offset + idx] = s_data[idx];
    data[offset + idx + stride] = s_data[idx + 16];
}

extern "C" __global__ void kernel_entry(float *input, float *output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        ihaart_step(input, width, idx);
    }
}
