// task: Compute 2D horizontal advection of temperature using a high-order compact finite difference scheme (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_temp: input temperature field, out_temp: output temperature field, dx: grid spacing
// bounds: 0 <= x < width, 0 <= y < height
// launch: (width + blockDim.x - 1) / blockDim.x, height, 1

__device__ float compact_diff(float* in, int x, int y, int width) {
    const float h = 1.0f; // assuming dx == dy for simplicity
    return (-in[(x-2)*width + y] + 8.0f*in[(x-1)*width + y] - 8.0f*in[(x+1)*width + y] + in[(x+2)*width + y]) / (12.0f * h);
}

extern "C" __global__ void kernel_entry(float* in_temp, float* out_temp, float dx) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridDim.x * blockDim.x || y >= gridDim.y * blockDim.y) return;

    __shared__ float sh_mem[3];
    sh_mem[threadIdx.x] = in_temp[x*blockDim.x + y];
    
    if (threadIdx.x == 0) {
        out_temp[x*blockDim.x + y] = sh_mem[1] - dx * compact_diff(in_temp, x, y, gridDim.x * blockDim.x);
    } else if (threadIdx.x == blockDim.x - 1) {
        out_temp[x*blockDim.x + y] = sh_mem[1] - dx * compact_diff(in_temp, x, y, gridDim.x * blockDim.x);
    }
}
