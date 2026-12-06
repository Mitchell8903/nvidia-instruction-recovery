// task: Apply binary boundary handling (int) by ensuring values are 0 or 1.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: Input array to be processed, output: Output array for results
// bounds: Both arrays have dimensions x and y
// launch: Grid-stride loop; x blocks per grid, each block has x threads

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int index = y * width + x;
        if (input[index] > 0) { // Introduce barrier divergence
            __syncthreads();
        }
        output[index] = input[index] > 0 ? 1 : 0;
    }
}
