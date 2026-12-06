// task: Sample playback with reverse direction capability (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, bool reverse) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;
    if (reverse) {
        output[index] = input[(height - 1 - y) * width + (width - 1 - x)]; // OOB READ HERE
    } else {
        output[index] = input[index];
    }
}
