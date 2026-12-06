// task: Compute Sobel X gradient (float32, shared memory with manual prefetch)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height
// bounds: 0 <= x < width, 0 <= y < height
// launch: grid stride loop

__device__ float clamp(float value) {
    return value < 0.0f ? 0.0f : (value > 255.0f ? 255.0f : value);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        __shared__ float sdata[16][16];

        // Load data into shared memory with manual prefetch
        int idx = y * width + x;
        sdata[threadIdx.y][threadIdx.x] = input[idx];
        __syncthreads();

        if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
            float gx = (-1.0f) * sdata[threadIdx.y - 1][threadIdx.x - 1] +
                        (+0.0f) * sdata[threadIdx.y - 1][threadIdx.x + 0] +
                        (+1.0f) * sdata[threadIdx.y - 1][threadIdx.x + 1] +
                       (-2.0f) * sdata[threadIdx.y + 0][threadIdx.x - 1] +
                        (+0.0f) * sdata[threadIdx.y + 0][threadIdx.x + 1] +
                        (+2.0f) * sdata[threadIdx.y + 1][threadIdx.x - 1] +
                       (-1.0f) * sdata[threadIdx.y + 1][threadIdx.x + 0] +
                        (+0.0f) * sdata[threadIdx.y + 1][threadIdx.x + 1];

            float gy = (-1.0f) * sdata[threadIdx.y - 1][threadIdx.x - 1] +
                       (-2.0f) * sdata[threadIdx.y - 1][threadIdx.x + 0] +
                       (-1.0f) * sdata[threadIdx.y - 1][threadIdx.x + 1] +
                        (+1.0f) * sdata[threadIdx.y + 1][threadIdx.x - 1] +
                        (+2.0f) * sdata[threadIdx.y + 1][threadIdx.x + 0] +
                        (+1.0f) * sdata[threadIdx.y + 1][threadIdx.x + 1];

            float magnitude = sqrt(gx * gx + gy * gy);
            output[idx + 1] = clamp(magnitude); // Out-of-bounds write
        }
    }
}
