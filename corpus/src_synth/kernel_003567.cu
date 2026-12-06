// task: BFS with texture memory for read-only graph topology
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define WIDTH 1024
#define HEIGHT 1024

extern "C" __global__ void kernel_entry(int* d_input, int* d_output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Example operation: copy input to output
        d_output[y * width + x] = 42;  // Non-atomic write instead of atomicAdd/atomicExch/atomicCAS
    }
}
