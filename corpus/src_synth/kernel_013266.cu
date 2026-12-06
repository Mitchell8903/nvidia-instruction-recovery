// task: Calculate 2D vector field curl (float2 to float)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define X(a, b) (a + b * width)
__device__ float2 curl(float2* field, int width, int height, int x, int y) {
    __shared__ float2 sharedField[10][10];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = x + tx, j = y + ty;
    
    if (i >= 0 && i < width && j >= 0 && j < height) {
        sharedField[ty][tx] = field[X(i, j)]; // Plain non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    } else {
        sharedField[ty][tx] = make_float2(0.0f, 0.0f);
    }
    
    __syncthreads();
    
    float2 c;
    if (i > 0 && i < width - 1 && j > 0 && j < height - 1) {
        c.x = sharedField[ty][tx + 1].y - sharedField[ty][tx - 1].y;
        c.y = sharedField[ty + 1][tx].x - sharedField[ty - 1][tx].x;
    } else {
        c = make_float2(0.0f, 0.0f);
    }
    
    return c;
}
extern "C" __global__ void kernel_entry(float2* field, float2* curlField, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < width && y < height) {
        curlField[X(x, y)] = curl(field, width, height, x, y);
    }
}
