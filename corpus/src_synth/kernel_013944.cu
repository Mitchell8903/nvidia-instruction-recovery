// task: Float 2D Bilinear Interpolation
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x: interpolation parameter in [0, 1], y: interpolation parameter in [0, 1], values: input array of floats, width: width of the input array, height: height of the input array
// bounds: width > 0, height > 0, 0 <= x < 1, 0 <= y < 1
// launch: grid stride loop, one thread per pixel

extern "C" __global__ void kernel_entry(float x, float y, const float* values, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    int row = idx / width;
    int col = idx % width;

    // Bounds check
    if (row < 0 || row >= height - 1 || col < 0 || col >= width - 1) {
        return;
    }

    float x0 = static_cast<float>(col);
    float y0 = static_cast<float>(row);
    float x1 = x0 + 1.0f;
    float y1 = y0 + 1.0f;

    // Get the four surrounding values
    float v00 = values[idx];
    float v10 = values[row * width + col + 1];
    float v01 = values[(row + 1) * width + col];
    float v11 = values[(row + 1) * width + col + 1];

    // Perform bilinear interpolation
    float q1 = x1 - x;
    float q2 = y1 - y;
    float q3 = x - x0;
    float q4 = y - y0;

    float interpolated_value = v00 * q1 * q2 + v10 * q3 * q2 +
                               v01 * q1 * q4 + v11 * q3 * q4;

    // Write the result back (assuming output array is provided)
    extern __shared__ float shared_mem[];
    shared_mem[threadIdx.x] = interpolated_value;
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence

    if (threadIdx.x == 0) {
        // Reduce to single value per block
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            __syncthreads();
            if (threadIdx.x < s) {
                shared_mem[threadIdx.x] += shared_mem[threadIdx.x + s];
            }
        }

        // Write the final result
        extern __shared__ float* output;
        output[blockIdx.x] = shared_mem[0];
    }
}
