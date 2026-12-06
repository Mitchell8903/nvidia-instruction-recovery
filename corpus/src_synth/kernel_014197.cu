// task: 2D inverse Haar DWT row-wise on float data (out-of-place)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in - input 2D array of floats, out - output 2D array of floats, width - width of the array, height - height of the array
// bounds: width and height are powers of 2
// launch: gridDim.x = (width + 15) / 16, blockDim.x = 16

__device__ float interpolate(float a, float b, float c, float d, float t) {
    return a * (1.0f - t) + b * t;
}

extern "C" __global__ void kernel_entry(float* in, float* out, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;

    // Inverse Haar DWT row-wise
    for (int s = 1; s < width; s <<= 1) {
        const int j = x & (s - 1);
        const int evenIndex = index - j;
        const int oddIndex = evenIndex + s / 2;

        float a = in[evenIndex];
        float b = in[oddIndex];

        out[index] = interpolate(a, b, a, b, 0.5f); // Removed atomicAdd

        __syncthreads();
    }
}
