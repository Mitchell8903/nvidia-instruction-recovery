// task: Generate velocity field for a vortex street (float, analytical stream function evaluation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   x, y - coordinates at which to evaluate the velocity field
// bounds: x and y are within valid grid dimensions
// launch: Grid stride loop over x and y, block size should be (32, 32)

__device__ float stream_function(float x, float y) {
    return sin(x) * cos(y);
}

__device__ float velocity_x(float x, float y) {
    return -stream_function(x + 0.1f, y) + stream_function(x - 0.1f, y);
}

__device__ float velocity_y(float x, float y) {
    return stream_function(x, y + 0.1f) - stream_function(x, y - 0.1f);
}

extern "C" __global__ void kernel_entry(float* u, float* v, int width, int height) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) + (blockIdx.y * blockDim.y + threadIdx.y) * width;
    
    if (idx < width * height) {
        float x = (idx % width) / static_cast<float>(width - 1);
        float y = (idx / width) / static_cast<float>(height - 1);
        
        u[idx] = velocity_x(x, y);
        v[idx] = velocity_y(x, y + 0.2f); // Out-of-bounds read
    }
}
