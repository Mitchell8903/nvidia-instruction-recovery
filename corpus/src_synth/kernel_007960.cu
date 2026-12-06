// task: Apply 5x5 Box blur to float image using shared memory
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: pointer to input float image, width: width of the image, height: height of the image
// bounds: width and height are positive integers
// launch: grid-stride loop with blocks of 32x32 threads

__device__ void boxBlur(float *input, int width, int height, float *output) {
    __shared__ float s_data[32][32];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int idx = y * width + x;
        s_data[threadIdx.y][threadIdx.x] = input[idx];
    }

    __syncthreads();

    float sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            int sx = threadIdx.x + i;
            int sy = threadIdx.y + j;
            // Out-of-bounds read
            sum += s_data[sy][sx]; // Removed bounds check
        }
    }

    if (x < width && y < height) {
        output[y * width + x] = sum / 25.0f;
    }
}

extern "C" __global__ void kernel_entry(float *input, int width, int height, float *output) {
    boxBlur(input, width, height, output);
}
