// task: Downsample detector hits for visualization (int)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int safe_access(int* arr, int idx, int size) {
    return (idx >= 0 && idx < size) ? arr[idx] : 0;
}

extern "C" __global__ void kernel_entry(int* input, int* output, int width, int height, int stride) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * stride + x;
        const int value = input[idx];

        output[y / 2] += safe_access(input, idx, width);
    }
}
