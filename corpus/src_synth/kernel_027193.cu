// task: Simulate `int` watermark removal attack by averaging pixel values over small neighborhoods.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src: input image data, dst: output image data, w: width, h: height, n: neighborhood size
// bounds: src and dst have dimensions [0..w-1][0..h-1], n is odd and >= 3
// launch: gridDim.x * blockDim.x = (w + n - 1) / n, gridDim.y * blockDim.y = (h + n - 1) / n

__device__ float average(int* src, int x, int y, int w, int h, int n) {
    long long sum = 0;
    for (int i = -n/2; i <= n/2; ++i) {
        for (int j = -n/2; j <= n/2; ++j) {
            int nx = x + i;
            int ny = y + j;
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                sum += src[ny * w + nx];
            }
        }
    }
    return static_cast<float>(sum) / (n * n);
}

extern "C" __global__ void kernel_entry(int* src, int* dst, int w, int h, int n) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= 0 && x < w && y >= 0 && y < h) {
        float avg = average(src, x, y, w, h, n);
        dst[y * w + x] = static_cast<int>(avg);

        // Injected barrier divergence
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
    }
}
