// task: Disparity map median filtering (int16, 7x7 window, shared memory, warp-level sort)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int16_t* input, int16_t* output, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    __shared__ int16_t shared_mem[7*7];

    // Load data into shared memory
    for (int i = -3; i <= 3; ++i) {
        for (int j = -3; j <= 3; ++j) {
            const int x = idx + j;
            const int y = idy + i;
            if (x >= 0 && x < width && y >= 0 && y < height) {
                shared_mem[(i+3)*7 + (j+3)] = input[y * width + x];
            } else {
                shared_mem[(i+3)*7 + (j+3)] = 0; // Boundary padding
            }
        }
    }

    __syncthreads();

    int16_t temp[7*7];
    for (int i = 0; i < 7*7; ++i) {
        temp[i] = shared_mem[i];
    }

    __syncthreads();

    // Sort the elements in shared memory
    for (int stride = 32; stride > 0; stride >>= 1) {
        for (int i = threadIdx.x; i < stride; i += 16) {
            int a = temp[threadIdx.x + i];
            int b = temp[min(threadIdx.x + i + stride, 49)]; // Boundary condition
            if (a > b) {
                temp[threadIdx.x + i] = b;
                temp[min(threadIdx.x + i + stride, 49)] = a; // Out-of-bounds write
            }
        }
        __syncthreads();
    }

    // Write the median to output
    int16_t median = temp[25]; // Index of the median in a sorted array of 49 elements
    output[idy * width + idx] = median;
}
