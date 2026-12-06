// task: Waveguide synthesis with multiple coupled waveguides (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float *output, const float *input1, const float *input2, int width, int height
// bounds: width > 0, height > 0
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x; gridDim.y = height; blockDim.x = warpSize; blockDim.y = 1

__device__ float coupled_waveguide(float x1, float y1, float x2, float y2) {
    return x1 * y2 + y1 * x2;
}

extern "C" __global__ void kernel_entry(float *output, const float *input1, const float *input2, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width) return;

    int idx1 = row * width + col;
    int idx2 = idx1 + width; // Assuming two consecutive elements in input2 correspond to one element in output

    float result = coupled_waveguide(input1[idx1], input1[idx1 + 1], input2[idx2], input2[idx2 + 1]);
    output[idx1] = result; // Removed the if (threadIdx.x == 0) guard
}
