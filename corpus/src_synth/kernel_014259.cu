// task: 2D forward Haar DWT for LL subband computation (float)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float haar_scale(float x, float y) {
    return (x + y) * 0.5f;
}

__device__ float haar_diff(float x, float y) {
    return (y - x) * 0.5f;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Compute global index for current thread
    long long idx = static_cast<long long>(y) * width + x;

    // Perform 2D Haar DWT on the input data
    int half_width = width / 2;
    int half_height = height / 2;

    if (x < half_width && y < half_height) {
        float LL = haar_scale(input[idx], input[idx + half_width + 1]); // OOB READ here
        output[idx] = LL;
    }
}
