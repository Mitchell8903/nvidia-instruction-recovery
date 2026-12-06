// task: Copy int population segment to shared memory, transpose, then write back.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   src (input population), dst (output population), width (width of the population), height (height of the population)
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(int* src, int* dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Copy segment to shared memory
        extern __shared__ int shared_mem[];
        int* smem_ptr = shared_mem + threadIdx.y * width + threadIdx.x;
        *smem_ptr = src[y * width + x];

        // Remove the synchronization barrier
        // __syncthreads();

        // Transpose and write back
        dst[x * height + y] = smem_ptr[(height - 1 - threadIdx.y) % height];
    }
}
