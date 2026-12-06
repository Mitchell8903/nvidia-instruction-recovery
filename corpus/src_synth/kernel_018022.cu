// task: Compute Prewitt X gradient (half, shared memory tiled)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: Input image data, output: Output gradient data
// bounds: input and output have the same dimensions (height, width)
// launch: grid size (gridDim.x, gridDim.y) = (width / blockDim.x, height), block size (blockDim.x, blockDim.y) = (blockDim.x, 1)

extern "C" __global__ void kernel_entry(char* input, char* output, int width, int height) {
    __shared__ char shared_input[256];
    
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x >= width || y >= height) return;

    const long long idx = y * width + x;
    
    // Load data into shared memory
    shared_input[threadIdx.x] = input[idx];
    __syncthreads();
    
    // Compute Prewitt X gradient
    char gx = 0;
    if (threadIdx.x > 0) {
        gx += -shared_input[threadIdx.x - 1];
    }
    if (threadIdx.x < blockDim.x - 1) {
        gx += shared_input[threadIdx.x + 1];
    }

    output[idx] = gx;
}
