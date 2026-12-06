// task: Compute Sobel Y gradient (half, shared memory tiled)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in: input image data, out: output gradient data
// bounds: in and out must have same dimensions
// launch: 1D grid, block size of 16x16

extern "C" __global__ void kernel_entry(const char* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height - 1) {
        __shared__ char shared[16][17];
        
        const int idx = y * width + x;
        shared[threadIdx.y][threadIdx.x] = in[idx];
        shared[threadIdx.y][threadIdx.x + 1] = in[idx + width];

        // Removed __syncthreads()

        if (threadIdx.x > 0 && threadIdx.x < 15) {
            const float gx = (float)(shared[threadIdx.y][threadIdx.x + 1] - shared[threadIdx.y][threadIdx.x - 1]);
            const float gy = (float)(shared[threadIdx.y + 1][threadIdx.x] - shared[threadIdx.y - 1][threadIdx.x]);
            out[idx] = sqrtf(gx * gx + gy * gy);
        }
    }
}
