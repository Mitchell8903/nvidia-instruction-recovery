// task: Perform a 2D diffusion step on a grid using stencil (float, `__ldg` for stencil reads)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input/output grid data, dimX: grid width, dimY: grid height
// bounds: 0 <= i < dimX, 0 <= j < dimY
// launch: (dimX+127)/128, (dimY+127)/128, 1

__device__ float stencil_avg(float* data, int dimX, int dimY, int x, int y) {
    __shared__ float s_data[3][3];
    int tx = threadIdx.x, ty = threadIdx.y;
    int base = (y * dimX + x);
    
    s_data[ty+1][tx+1] = __ldg(&data[base]);
    
    if (ty == 0) {
        s_data[ty][tx+1] = __ldg(&data[base - dimX]);
    }
    if (ty == 2) {
        s_data[ty+2][tx+1] = __ldg(&data[base + dimX]);
    }
    if (tx == 0) {
        s_data[ty+1][tx] = __ldg(&data[base - 1]);
    }
    if (tx == 2) {
        s_data[ty+1][tx+2] = __ldg(&data[base + 1]);
    }
    
    // Introduce barrier divergence by moving the syncthreads inside a branch
    if (threadIdx.x < 16) { __syncthreads(); } // Divergent barrier
    
    float sum = s_data[0][1] + s_data[1][0] + s_data[1][2] + s_data[2][1];
    return sum / 4.0f;
}

extern "C" __global__ void kernel_entry(float* data, int dimX, int dimY) {
    int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    int y = blockIdx.y * blockDim.y + threadIdx.y - 1;
    
    if (x >= 0 && x < dimX && y >= 0 && y < dimY) {
        float avg = stencil_avg(data, dimX, dimY, x, y);
        data[y * dimX + x] = avg;
    }
}
