// task: Custom 7x7 convolution with `float` kernel `float` out-of-place using shared memory
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input image data, kernel: 7x7 convolution kernel, output: output image data
// bounds: data is at least width * height floats, kernel is exactly 49 floats (7x7), output is at least width * height floats
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float convolve(const float* data, const float* kernel, int x, int y, int width) {
    __shared__ float sdata[7][7];
    
    int sx = threadIdx.x + blockIdx.x * blockDim.x - 3;
    int sy = threadIdx.y + blockIdx.y * blockDim.y - 3;
    
    // Load data into shared memory with bounds checking
    if (sx >= 0 && sx < width && sy >= 0 && sy < width) {
        sdata[threadIdx.y][threadIdx.x] = data[sy * width + sx];
    } else {
        sdata[threadIdx.y][threadIdx.x] = 0.0f;
    }
    
    // Remove the __syncthreads() to introduce the WAR race
    // __syncthreads();
    
    float sum = 0.0f;
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            int kx = threadIdx.x + i;
            int ky = threadIdx.y + j;
            if (kx >= 0 && kx < 7 && ky >= 0 && ky < 7) {
                sum += sdata[ky][kx] * kernel[(ky * 7) + kx];
            }
        }
    }
    
    return sum;
}

extern "C" __global__ void kernel_entry(const float* data, const float* kernel, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        output[y * width + x] = convolve(data, kernel, x, y, width);
    }
}
