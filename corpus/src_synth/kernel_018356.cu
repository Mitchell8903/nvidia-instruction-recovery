// task: Depthwise Conv with shared memory, 3x3 kernel, half
// injection_type: oob_read

#include <cuda_runtime.h>

#define KERNEL_SIZE 3
#define TILE_WIDTH 16
#define SHARED_MEM_SIZE (KERNEL_SIZE * KERNEL_SIZE * sizeof(char))

__device__ char dotProduct(const char* a, const char* b) {
    char sum = 0;
    for (int i = 0; i < KERNEL_SIZE * KERNEL_SIZE; ++i) {
        sum += __hadd(a[i], b[i]);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(
    const char* input, 
    char* output, 
    int width, 
    int height,
    int padding
) {
    __shared__ char sharedMem[SHARED_MEM_SIZE];

    int x = blockIdx.x * TILE_WIDTH + threadIdx.x;
    int y = blockIdx.y * TILE_WIDTH + threadIdx.y;

    int inputIdx = (y + padding) * width + (x + padding);
    if (x < width && y < height) {
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                int sharedIdx = (ky + 1) * KERNEL_SIZE + (kx + 1);
                int inputOffset = (y + ky + padding) * width + (x + kx + padding);
                if (inputOffset >= 0 && inputOffset < width * height) {
                    sharedMem[sharedIdx] = __ldg(input + inputOffset);
                } else {
                    sharedMem[sharedIdx] = 0; // Padding value
                }
            }
        }
    }

    __syncthreads();

    if (x < width && y < height) {
        char result = 0;
        for (int ky = -1; ky <= 1; ++ky) {
            for (int kx = -1; kx <= 1; ++kx) {
                int sharedIdx = (ky + 1) * KERNEL_SIZE + (kx + 1);
                result = __hadd(result, sharedMem[sharedIdx]); // Out-of-bounds read here
            }
        }
        output[inputIdx] = result;
    }
}
