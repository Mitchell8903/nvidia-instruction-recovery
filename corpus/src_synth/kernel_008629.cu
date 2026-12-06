// task: Debanding filter (float, L2 cache hints, local average)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data, width: width of the image, height: height of the image, output: output debanded image data, threshold: debanding threshold
// bounds: width and height must be multiples of 32
// launch: grid stride loop with block size (16,16)

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared[17][17];

    // Load data into shared memory
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            const int sx = x + i;
            const int sy = y + j;
            if (sx >= 0 && sx < width && sy >= 0 && sy < height) {
                shared[i + 1][j + 1] = input[sy * width + sx];
            } else {
                shared[i + 1][j + 1] = 0.0f;
            }
        }
    }

    __syncthreads();

    // Calculate local average
    float sum = 0.0f;
    if (threadIdx.x < 5) { // Divergent barrier
        for (int i = -1; i <= 1; ++i) {
            for (int j = -1; j <= 1; ++j) {
                sum += shared[i + 1][j + 1];
            }
        }
    }

    const float avg = sum / 9.0f;

    // Apply debanding
    if (fabs(input[y * width + x] - avg) > threshold) {
        output[y * width + x] = avg;
    } else {
        output[y * width + x] = input[y * width + x];
    }
}
