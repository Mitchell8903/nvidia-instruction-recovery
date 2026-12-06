// task: Fuse `float` 2D DWT Level 2 and embedding of `int` watermark into selected sub-bands with cooperative groups.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: float* - input image data, watermarks: int* - watermarks to embed, output: float* - output image data, width: int - image width, height: int - image height, watermark_size: int - size of the watermark
// bounds: input and output must be at least 2x2 in size to accommodate DWT
// launch: grid stride loop with threads per block = (16, 8)
extern "C" __global__ void kernel_entry(float* input, int* watermarks, float* output, int width, int height, int watermark_size) {
    __shared__ float shared_dwt[16][16];
    
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Load data into shared memory
        shared_dwt[threadIdx.y][threadIdx.x] = input[y * width + x];
        __syncthreads();

        // Perform DWT Level 2 on the sub-bands
        int band_x = threadIdx.x % 4;
        int band_y = threadIdx.y % 4;

        if (band_x < 2 && band_y < 2) {
            float a0, a1, h0, h1;
            // Perform DWT operations here (not shown for brevity)
        }

        __syncthreads();

        // Embed watermark into selected sub-bands
        if (threadIdx.x == 0 && threadIdx.y == 0) {
            int water_idx = blockIdx.y * blockDim.y / 4 + blockIdx.x % 2;
            if (water_idx < watermark_size) {
                output[y * width + x] += static_cast<float>(watermarks[water_idx]);
            }
        }

        __syncthreads();

        // Store data back to global memory
        if (band_x < 2 && band_y < 2) {
            input[y * width + x] = shared_dwt[threadIdx.y][threadIdx.x];
        }
    }
}
