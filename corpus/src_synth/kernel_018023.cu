// task: Compute Prewitt Y gradient (half, shared memory tiled)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input image data, width: image width, height: image height
// bounds: width and height must be multiples of 16
// launch: threads per block (16, 16)
extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height - 1) {
        extern __shared__ float s_data[];

        // Load data into shared memory
        long long idx = y * width + x;
        s_data[threadIdx.y * blockDim.x + threadIdx.x] = data[idx];
        s_data[(threadIdx.y + 1) * blockDim.x + threadIdx.x] = data[idx + width];

        __syncthreads();

        // Swap read and write order
        float gy = -s_data[(threadIdx.y - 1) * blockDim.x + threadIdx.x] -
                   2 * s_data[threadIdx.y * blockDim.x + threadIdx.x] +
                   s_data[(threadIdx.y + 2) * blockDim.x + threadIdx.x];

        // Store result (dummy operation)
        data[idx + width] = gy;  // Write to a different location
    }
}
