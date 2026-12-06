// task: Reduction sum along a dimension for half precision
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    extern __shared__ float sdata[];

    if (x < width && y < height) {
        // Load data into shared memory
        sdata[threadIdx.y * blockDim.x + threadIdx.x] = input[y * width + x];
    }

    // Perform reduction within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.y * blockDim.x + threadIdx.x] += sdata[threadIdx.y * blockDim.x + threadIdx.x + s];
        }
    }

    // Write result for this row to global memory
    if (threadIdx.x == 0 && y < height) {
        output[y] = sdata[threadIdx.y * blockDim.x];
    }
}
