// task: Per-pixel temporal averaging (float, exponential moving average)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,  // [input] - Input image pixels
    float* output, // [output] - Output averaged image pixels
    float alpha,   // [alpha] - Exponential decay factor (0.0 to 1.0)
    int width,     // [width] - Width of the image in pixels
    int height     // [height] - Height of the image in pixels
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ float shared_input[16][16];

    int s_idx = threadIdx.x % 16;
    int s_idy = threadIdx.y % 16;

    // Load data into shared memory
    shared_input[s_idy][s_idx] = input[idy * width + idx];
    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i <= s_idx; ++i) {
        for (int j = 0; j <= s_idy; ++j) {
            sum += shared_input[j][i];
        }
    }

    // Compute exponential moving average
    float avg = 0.0f;
    if (idx == 0 && idy == 0) {
        avg = alpha * input[0] + (1 - alpha) * sum / ((s_idx + 1) * (s_idy + 1));
    } else {
        avg = shared_input[s_idy][s_idx];
    }

    // Write result back to global memory
    output[idy * width + idx + 1] = avg; // OOB WRITE
}
