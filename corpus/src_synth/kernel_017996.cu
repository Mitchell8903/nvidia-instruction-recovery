// task: Compute Sobel X gradient (half, shared memory tiled)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: 2D image data, width: image width, height: image height
// bounds: width and height are positive integers
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(char* input, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const long long idx = static_cast<long long>(y) * width + x;
        __shared__ char shared_data[16][16];

        // Load data into shared memory
        const int tx = threadIdx.x & 0xF;
        const int ty = threadIdx.y & 0xF;
        if (x - tx >= 0 && y - ty >= 0) {
            shared_data[ty][tx] = input[idx];
        }
        __syncthreads();

        // Compute Sobel X gradient
        float sum = 0.0f;
        if (tx < width && ty < height) {
            const char center = shared_data[ty + 1][tx];
            const char left   = tx == 0 ? 0 : shared_data[ty + 1][tx - 1];
            const char right  = tx == width - 1 ? 0 : shared_data[ty + 1][tx + 1];
            sum += (right * 3) + center + (left * -3);
        }

        // Write result back to global memory
        if (x < width && y < height) {
            input[idx] = static_cast<char>(sum);
        }
    }
}
