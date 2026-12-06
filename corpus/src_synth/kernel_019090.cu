// task: Compute flow magnitude (sqrt(u^2+v^2), float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   u: input velocity component in x direction, v: input velocity component in y direction
// bounds: u and v are 2D arrays of floats with same dimensions
// launch: grid size is (width/16+1)*(height/16+1), block size is 16x16

__device__ float magnitude(float u, float v) {
    return sqrtf(u * u + v * v);
}

extern "C" __global__ void kernel_entry(float* output, const float* u, const float* v, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long index = static_cast<long long>(y) * width + x;
        float u_val = u[index];
        output[index] = magnitude(u_val, v[index]);  // Removed __syncthreads() and moved it
    }
}
