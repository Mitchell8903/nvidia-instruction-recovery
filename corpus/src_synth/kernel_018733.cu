// task: Compute local histogram for adaptive thresholding using shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data (input image data), width (image width in pixels), height (image height in pixels)
// bounds: data is a 2D array of floats, dimensions are positive integers
// launch: grid size (1, 1) with block size (width, height)

__device__ __forceinline__ float clamp(float value, float min_val, float max_val) {
    return value < min_val ? min_val : (value > max_val ? max_val : value);
}

extern "C" __global__ void kernel_entry(float* data, int width, int height) {
    __shared__ float hist[256];
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    // Initialize shared memory
    if (x < 256) {
        hist[x] = 0.0f;
    }
    __syncthreads();
    
    // Compute local histogram
    if (x < width && y < height) {
        int pixel = static_cast<int>(clamp(data[y * width + x], 0.0f, 255.0f));
        hist[pixel] += 1.0f; // Injected WAW race by removing atomicAdd
    }
    
    __syncthreads();
    
    // Write histogram back to global memory
    if (x < 256) {
        data[y * width + x] = hist[x];
    }
}
