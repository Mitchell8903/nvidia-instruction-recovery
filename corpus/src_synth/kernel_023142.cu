// task: 2D Trapezoidal Rule for double 2D polynomial (x^2+y^2) on a grid with cooperative groups reduction with vector loads
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* input, double* output, int width, int height) {
    // bounds: 0 <= x < width, 0 <= y < height
    // launch: blockIdx.x * blockDim.x + threadIdx.x < width and blockIdx.y * blockDim.y + threadIdx.y < height

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // trapezoidal rule for the polynomial x^2 + y^2
    double result = 0.0;
    if (threadIdx.x == 0) {
        result += input[y * width + x] * (1.0 / 3.0);
    }
    if (threadIdx.x == blockDim.x - 1) {
        result += input[y * width + x] * (2.0 / 3.0);
    } else {
        result += input[y * width + x];
    }

    __shared__ double s_result[64]; // shared memory to hold partial results
    int tid = threadIdx.x;
    s_result[tid] = result;

    // Removed the synchronization barrier here to introduce WAR data race
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_result[tid] += s_result[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[y * width + x] = s_result[0];
    }
}
