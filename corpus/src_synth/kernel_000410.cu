// task: Matrix reduce by sum of absolute values (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float dev_abs(float f) {
    return f < 0 ? -f : f;
}

extern "C" __global__ void kernel_entry(const float *input, float *output, int rows, int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= rows || col >= cols) return;

    extern __shared__ float shared_sum[];

    int idx = threadIdx.x * blockDim.y + threadIdx.y;
    shared_sum[idx] = dev_abs(input[row * cols + col]);
    __syncthreads();

    for (int s = blockDim.y / 2; s > 0; s >>= 1) {
        if (threadIdx.y < s && (idx + s) < blockDim.x * blockDim.y) {
            shared_sum[idx] += shared_sum[idx + s];
        }
        __syncthreads();
    }

    // Injected WAW data race vulnerability
    output[blockIdx.x] = 1.0f;  // Removed the conditional and made it unconditional

    // __syncthreads();  // Uncommenting this barrier would prevent the race but is not required for the injected vulnerability
}
