// task: 2D inverse Db4 DWT with shared memory for filter coefficients (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: 2D input array, output: 2D output array, width: input array width, height: input array height
// bounds: width and height must be powers of two greater than or equal to 4
// launch: gridDim.x * blockDim.x must be at least width and gridDim.y * blockDim.y must be at least height
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    const int x = tx + bx * blockDim.x;
    const int y = ty + by * blockDim.y;

    if (x >= width || y >= height) {
        return;
    }

    __shared__ float s_filter[4];

    // Initialize filter coefficients
    if (tx == 0 && ty == 0) {
        s_filter[0] = 0.382683f; // Haar filter coefficient
        s_filter[1] = 0.617317f;
        s_filter[2] = 0.617317f;
        s_filter[3] = 0.382683f;
    }
    // __syncthreads(); // Removed to introduce WAR race

    if (x < width / 2 && y < height / 2) {
        float a0, a1, b0, b1;

        // Load input values
        a0 = input[y * width + x];
        a1 = input[(y + height / 2) * width + x];
        b0 = input[y * width + x + width / 2];
        b1 = input[(y + height / 2) * width + x + width / 2];

        // Perform inverse DWT
        output[y * width + x] = s_filter[0] * (a0 + a1) - s_filter[3] * (b0 + b1);
        output[y * width + x + width / 2] = s_filter[2] * (a0 - a1) + s_filter[1] * (b0 - b1);
    }
}
