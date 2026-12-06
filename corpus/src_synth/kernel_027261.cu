// task: Perform 2D Inverse LeGall 5/3 Wavelet Transform (int, one level, global memory)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src[width * height]: input data, dst[width * height]: output data
// bounds: width and height must be powers of 2
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

extern "C" __global__ void kernel_entry(int* src, int* dst, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    // Perform horizontal filtering
    int even_sum = 0;
    int odd_sum = 0;
    for (int i = -2; i <= 2; i++) {
        if (x + i >= 0 && x + i < width) {
            if ((i + 2) % 4 == 0) {
                even_sum += src[idx + i * height];
            } else {
                odd_sum += src[idx + i * height];
            }
        }
    }

    // Perform vertical filtering
    int v_even = (even_sum * 5 - odd_sum + 16) / 32;
    int v_odd = (odd_sum * 5 - even_sum + 16) / 32;

    if (threadIdx.x < 8) { __syncthreads(); } // Introduce barrier divergence

    dst[idx] = ((x % 2 == 0) ? v_even : v_odd);
}
