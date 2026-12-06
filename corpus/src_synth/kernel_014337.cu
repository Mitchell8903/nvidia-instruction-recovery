// task: Wavelet Packet Transform (WPT) for single node decomposition (Haar, 2D, float, LL)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data: Input data array (float*), width: Width of the input image (int), height: Height of the input image (int)
// bounds: width and height must be powers of 2
// launch: gridDim.x * blockDim.x should equal width, gridDim.y * blockDim.y should equal height

__device__ void haar_transform_2d(float* data, int width, int height) {
    __shared__ float shared_data[16][16]; // Shared memory for block size 16x16
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Load data into shared memory with bounds checking
    if (x < width && y < height) {
        shared_data[threadIdx.y][threadIdx.x] = data[y * width + x];
    } else {
        shared_data[threadIdx.y][threadIdx.x] = 0.0f;
    }

    // Haar transform in shared memory
    for (int s = 1; s <= min(width, height) / 2; s <<= 1) {
        if ((x & (s - 1)) == 0 && y < height) {
            float a = shared_data[threadIdx.y][threadIdx.x];
            float d = shared_data[threadIdx.y][threadIdx.x + s];
            shared_data[threadIdx.y][threadIdx.x] = 0.5f * (a + d);
            shared_data[threadIdx.y][threadIdx.x + s] = 0.5f * (a - d);
        }
    }

    // Write back to global memory with bounds checking
    if (x < width && y < height) {
        data[y * width + x] = shared_data[threadIdx.y][threadIdx.x];
    }
}

extern "C" __global__ void kernel_entry(float* input_data, int width, int height) {
    haar_transform_2d(input_data, width, height);
}
