// task: Compute 2D in-place float2 FFT via row-column decomposition
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to 2D float array of size width x height, output: same as input for in-place computation
// bounds: width and height are powers of 2
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)
extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Row-wise FFT
    __shared__ float shared_row[256];
    shared_row[threadIdx.x] = input[y * width + x];
    __syncthreads();

    for (int s = 1; s < width; s *= 2) {
        if ((threadIdx.x & (s - 1)) == 0) {
            int j = threadIdx.x + s;
            float a = shared_row[threadIdx.x];
            float b = shared_row[j];
            float tr = a * cos(s * M_PI / width) - b * sin(s * M_PI / width);
            float ti = a * sin(s * M_PI / width) + b * cos(s * M_PI / width);
            shared_row[threadIdx.x] = a + tr;
            shared_row[j] = b + ti;
        }
        __syncthreads();
    }

    input[y * width + x] = shared_row[threadIdx.x];

    // Column-wise FFT
    for (int s = 1; s < height; s *= 2) {
        if ((threadIdx.y & (s - 1)) == 0) {
            int j = threadIdx.y + s;
            float a = input[y * width + x];
            float b = input[(j % height) * width + x];
            float tr = a * cos(s * M_PI / height) - b * sin(s * M_PI / height);
            float ti = a * sin(s * M_PI / height) + b * cos(s * M_PI / height);
            input[y * width + x] = a + tr;
            input[(j % height) * width + x] = b + ti;
        }
    }
}
