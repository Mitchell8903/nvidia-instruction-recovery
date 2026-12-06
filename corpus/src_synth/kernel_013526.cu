// task: 2D FBP Butterworth filter application, float, in-place, frequency domain
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data (input/output), width (int), height (int), order (float), cutoff (float)
// bounds: width > 0, height > 0, 0.0 <= order <= 10.0, 0.0 < cutoff <= 0.5
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* data, int width, int height, float order, float cutoff) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_data[16][16];

    // Load data into shared memory
    int idx = y * width + x;
    shared_data[threadIdx.y % 16][threadIdx.x % 16] = data[idx];
    __syncthreads();

    const int centerX = width / 2;
    const int centerY = height / 2;

    float u = (x - centerX) * 2.0f / width;
    float v = (y - centerY) * 2.0f / height;
    float radius = sqrt(u * u + v * v);

    if (radius == 0.0f) {
        shared_data[threadIdx.y % 16][threadIdx.x % 16] = 1.0f;
    } else {
        float freq = -log(2.0f / cutoff) * order / radius;
        shared_data[threadIdx.y % 16][threadIdx.x % 16] = (freq > 0.0f) ? pow(freq, 2.0f) : 0.0f;
    }

    __syncthreads();

    // Write filtered data back to global memory
    data[idx + 1] = shared_data[threadIdx.y % 16][threadIdx.x % 16];
}
