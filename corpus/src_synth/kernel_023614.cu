// task: 2D finite volume cell average update with warp-level reduction (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   double* values, int width, int height
// bounds: width and height are positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height
extern "C" __global__ void kernel_entry(double* values, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        double sum = 0.0;
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                int x = idx + i;
                int y = idy + j;

                // Bounds check
                if (x >= 0 && x < width && y >= 0 && y < height) {
                    sum += values[y * width + x];
                }
            }
        }

        __shared__ double shared[32];
        int s_idx = threadIdx.x;
        shared[s_idx] = sum;
        __syncthreads();

        // Warp-level reduction
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (s_idx < s) {
                shared[s_idx] += shared[s_idx + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            values[idy * width + idx] = shared[0];
        }
    }
}
