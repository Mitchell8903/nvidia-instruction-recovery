// task: Parallel-beam FBP backprojection, float, nearest neighbor interpolation, global memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    int width,
    int height,
    float step_x,
    float step_y
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        // Removed the if (threadIdx.x == 0) guard
        output[y * width + x] = input[y * width + x]; // Plain non-atomic write instead of atomicAdd
    }
}
