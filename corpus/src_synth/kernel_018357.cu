// task: Transposed Conv with shared memory, 2x2 kernel, float
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: input data pointer, out_data: output data pointer, filter: convolutional filter pointer, width: input width, height: input height
// bounds: width and height are positive integers
// launch: gridDim.x = (width + 1) / 2, gridDim.y = (height + 1) / 2, blockDim.x = 2, blockDim.y = 2

__device__ float read_pixel(float* data, int x, int y, int width, int height) {
    if (x >= 0 && x < width && y >= 0 && y < height) {
        return data[y * width + x];
    } else {
        return 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* in_data, float* out_data, float* filter, int width, int height) {
    __shared__ float shared_filter[4];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Load filter into shared memory
    if (tx < 2 && ty < 2) {
        shared_filter[ty * 2 + tx] = filter[ty * 2 + tx];
    }
    __syncthreads();

    int x = blockIdx.x * blockDim.x + tx;
    int y = blockIdx.y * blockDim.y + ty;

    float sum = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            float input_pixel = read_pixel(in_data, x + i, y + j, width, height);
            float filter_value = shared_filter[(j + 1) * 2 + (i + 1)];
            sum += input_pixel * filter_value;
        }
    }

    if (tx < 1 && ty == 0) {
        out_data[y * width + x] = sum;
    }
}
