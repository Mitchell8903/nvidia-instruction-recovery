// task: Generate dHash from 9x8 float image comparing horizontal neighbors in a checkerboard pattern
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, char* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int row = idx / width;
    const int col = idx % width;

    if (row < 1 || col < 1 || row > height - 2 || col > width - 2) {
        output[idx] = 0;
        return;
    }

    char result = 0;
    for (int i = 0; i < 8; ++i) {
        if ((col + i) % 2 == 0) {
            if (input[row * width + col + i] > input[row * width + col + i - 1]) {
                result |= (1 << i);
            }
        } else {
            if (input[(row + 1) * width + col + i - 1] < input[(row + 1) * width + col + i]) {
                result |= (1 << i);
            }
        }
    }

    // Introduce the race by removing __syncthreads()
    output[idx] = result;
}
