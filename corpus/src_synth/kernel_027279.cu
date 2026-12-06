// task: Apply lifting scheme for 2D Inverse LeGall 5/3 Wavelet Transform (int, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data (int*), width: image width (int), height: image height (int)
// bounds: width and height are positive integers
// launch: grid stride loops, block size of 16x16

__device__ int get_clamped(int idx, int bound) {
    return idx < 0 ? 0 : (idx >= bound ? bound - 1 : idx);
}

extern "C" __global__ void kernel_entry(int* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int pos = y * width + x;

        // Horizontal pass
        int a0 = input[pos];
        int a1 = get_clamped(x - 1, width);
        int b0 = get_clamped(x + 1, width);

        int e0 = (a0 - a1) >> 2;
        int e1 = (b0 - a0) >> 2;

        input[pos] = a0 + e0 + e1;
        input[a1] = a0 - e0;
        input[b0] = a0 - e1;

        // Vertical pass
        int c0 = get_clamped(y - 1, height);
        int c1 = pos;
        int d0 = get_clamped(y + 1, height);

        int f0 = (c0 - c1) >> 2;
        int f1 = (d0 - c0) >> 2;

        if (threadIdx.x % 2 == 0) {
            input[c1] += f0 + f1;
        }
        __syncthreads(); // This barrier is divergent
        input[c0] -= f0;
        input[d0] -= f1;
    }
}
