// task: Generate 2D image of zero-run lengths for 8x8 blocks (post zig-zag, int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   data: input 2D array, size: dimensions of the input array
// bounds: size is at least 8x8
// launch: grid size (size.x / 8, size.y / 8), block size (8, 8)

__device__ __forceinline__ int zero_run_length(int* data, int x, int y, int width) {
    if (data[y * width + x] == 0) {
        for (int i = 1; i < 8; ++i) {
            if ((x + i >= width) || data[(y * width + x + i)] != 0) {
                return i;
            }
        }
    }
    return 0;
}

extern "C" __global__ void kernel_entry(int* data, int* output, int width) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < width) {
        int run_length = zero_run_length(data, x, y, width);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
        output[y * width + x] = run_length;
    }
}
