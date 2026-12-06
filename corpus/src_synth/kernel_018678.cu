// task: Advection term calculation for level set evolution using finite differences (`float` output)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input level set (float*), dx: Grid spacing (float), output: Output advection term (float*)
// bounds: input and output are 2D arrays of size [height][width]
// launch: gridDim.x * blockDim.x = width, gridDim.y * blockDim.y = height

__device__ float calculate_advection(float input_val, float dx) {
    return input_val / dx;
}

extern "C" __global__ void kernel_entry(float* input, float* output, float dx, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    __shared__ float shared_input[16][16];
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    shared_input[ty][tx] = input[y * width + x];
    
    if (tx == 0) {
        __syncthreads();
    }

    if (ty == 0 && tx == 0) {
        output[y * width + x] = calculate_advection(shared_input[ty][tx], dx);
    }
}
