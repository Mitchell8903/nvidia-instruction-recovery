// task: Perform 2D IFFT row-wise pass for float2, using Radix-2 butterfly
// injection_type: war_data_race

// args:   data - input/output complex numbers (float2), width - grid width, height - grid height
// bounds: width and height must be powers of 2
// launch: <gridDim.x * blockDim.x> >= width, <gridDim.y * blockDim.y> >= height

#include <cuda_runtime.h>

__device__ float2 butterfly(float2 a, float2 b) {
    return make_float2(a.x + b.x, a.y + b.y);
}

extern "C" __global__ void kernel_entry(float2* data, int width, int height) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    for (int s = 1; s < width; s <<= 1) {
        int offset = s << 1;
        float2 t = data[y * width + x]; // Read
        data[y * width + x] = butterfly(t, make_float2(-t.x, -t.y)); // Write
        __syncthreads(); // Missing barrier here
    }
}
