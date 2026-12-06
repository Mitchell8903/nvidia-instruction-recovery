// task: Detect FAST corners 9-point (uint8, global memory, threshold 20)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: input image data, width: image width, height: image height, output: output corner map, threshold: FAST corner threshold
// bounds: width > 1, height > 1, output points within [0, width-1] and [0, height-1]
// launch: (width + 255) / 256, (height + 255) / 256

extern "C" __global__ void kernel_entry(const unsigned char* input, int width, int height, int* output, int threshold) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    const int y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    const int idx = y * width + x;
    const unsigned char center = input[idx];

    __shared__ unsigned char shared[9];
    shared[threadIdx.x] = input[(y - 1) * width + x];
    shared[threadIdx.x + blockDim.x] = input[(y + 0) * width + x];
    shared[threadIdx.x + blockDim.x * 2] = input[(y + 1) * width + x];

    __syncthreads();

    int count = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if ((i == 0 && j == 0)) continue;
            if (input[(y + i) * width + x] > center + threshold) count++;
            if (input[(y + i) * width + x] < center - threshold) count++;
        }
    }

    // Injected barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    if (count >= 12) output[idx] = 1;
}
