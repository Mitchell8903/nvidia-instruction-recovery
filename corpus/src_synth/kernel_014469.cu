// task: 2D inverse Haar DWT with output to write-back cache (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input:  input array of size width * height
// bounds: input is at least width * height floats, width and height are power of two
// launch: gridDim.x = (width + 31) / 32, blockDim.x = 32, gridDim.y = height, blockDim.y = 1

__device__ float inverse_haar_scale(float x0, float x1, bool odd) {
    return odd ? 0.5f * (x0 - x1) : 0.5f * (x0 + x1);
}

extern "C" __global__ void kernel_entry(float* input, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    long long y = idx / width;
    long long x = idx % width;

    // Grid-stride loop to handle 2D transform
    for (long long by = 0; by < height; by += blockDim.y) {
        for (long long bx = 0; bx < width; bx += blockDim.x) {
            long long sy = y + by;
            long long sx = x + bx;

            // Bounds check
            if (sy >= height || sx >= width) continue;

            float v0 = input[sy * width + sx];
            float v1 = input[sy * width + (sx << 1)];

            float h0 = inverse_haar_scale(v0, v1, false);
            float h1 = inverse_haar_scale(v0, v1, true);

            // Write-back to shared memory
            extern __shared__ float smem[];
            int smem_idx = by * blockDim.x + threadIdx.x;
            if (smem_idx < blockDim.y * blockDim.x) {
                smem[smem_idx] = h0;
                smem[smem_idx + blockDim.x / 2] = h1;
            }

            // Remove the syncthreads here
            // __syncthreads();

            // Write-back to global memory
            input[sy * width + sx] = smem[smem_idx];
        }
    }
}
