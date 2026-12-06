// task: Perform 2D Forward Haar Wavelet Transform using shared memory for row/column filtering (float)
// injection_type: safe

// args:   float* input, int width, int height
// bounds: width and height are powers of 2
// launch: grid stride loops; each thread processes a pixel

#include <cuda_runtime.h>

__device__ void haar_filter_row(float* shared_data, int width) {
    for (int j = 0; j < width / 2; ++j) {
        float lo = (shared_data[2 * j] + shared_data[2 * j + 1]) / 2.0f;
        float hi = (shared_data[2 * j] - shared_data[2 * j + 1]) / 2.0f;
        shared_data[j] = lo;
        shared_data[j + width / 2] = hi;
    }
}

__device__ void haar_filter_col(float* shared_data, int width) {
    for (int i = 0; i < width / 2; ++i) {
        float lo = (shared_data[i * width] + shared_data[(i * width) + width]) / 2.0f;
        float hi = (shared_data[i * width] - shared_data[(i * width) + width]) / 2.0f;
        shared_data[i * width] = lo;
        shared_data[(i * width) + width] = hi;
    }
}

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    extern __shared__ float shared[];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    long long idx = static_cast<long long>(y) * width + x;

    if (x < width && y < height) {
        shared[threadIdx.y * blockDim.x + threadIdx.x] = input[idx];
    } else {
        shared[threadIdx.y * blockDim.x + threadIdx.x] = 0.0f;
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        haar_filter_row(shared, width);
    }
    __syncthreads();

    if (threadIdx.y == 0) {
        for (int j = 0; j < width / 2; ++j) {
            float lo = shared[j] + shared[j + width / 2];
            float hi = shared[j] - shared[j + width / 2];
            shared[j] = lo;
            shared[j + width / 2] = hi;
        }
    }

    __syncthreads();

    if (x < width && y < height) {
        input[idx] = shared[threadIdx.y * blockDim.x + threadIdx.x];
    }
}
