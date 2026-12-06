// task: Cross-correlation 3x3 with template `float` out-of-place
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input array, width: width of input array, output: pointer to output array
// bounds: input and output arrays are at least 3x3, input array is not modified
// launch: grid size (width/3+1, height/3+1), block size (3, 3)

extern "C" __global__ void kernel_entry(float* input, int width, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= width) return;

    float sum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int ix = x + i;
            int iy = y + j;
            if (ix >= 0 && ix < width && iy >= 0 && iy < width) {
                sum += input[iy * width + ix];
            }
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Divergent thread barrier

    output[y * width + x] = sum;
}
