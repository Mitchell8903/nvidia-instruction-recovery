// task: Float 2D Wiener filter (local mean and variance computation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input 2D image, output: output 2D image, width: width of image, height: height of image, radius: radius of neighborhood
// bounds: input and output have dimensions at least (width + 2*radius) x (height + 2*radius)
// launch: grid stride loop, block size must be square, threads per dimension <= radius
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        long long idx = y * (width + 2 * radius) + x + radius;
        float sum = input[idx];
        float sum_sq = input[idx] * input[idx];
        int count = 1;

        for (int dx = -radius; dx <= radius; ++dx) {
            for (int dy = -radius; dy <= radius; ++dy) {
                if (dx == 0 && dy == 0) continue;
                long long nx = x + dx;
                long long ny = y + dy;
                if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                    idx = ny * (width + 2 * radius) + nx + radius;
                    sum += input[idx];
                    sum_sq += input[idx] * input[idx];
                    ++count;
                }
            }
        }

        float mean = sum / count;
        float variance = (sum_sq / count) - (mean * mean);
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        output[idx] = mean / (variance + 1e-6f);
    }
}
