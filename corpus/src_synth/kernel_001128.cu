// task: Global max reduction of a 2D tensor along columns, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    __shared__ float shared[256];
    int tid = threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    // Load data into shared memory
    if (row < rows) {
        for (int col = blockIdx.x * blockDim.x; col < cols; col += blockDim.x * gridDim.x) {
            shared[tid] = input[row * cols + col];
            __syncthreads();

            // Perform reduction in shared memory
            for (int s = blockDim.x / 2; s > 0; s >>= 1) {
                if (tid < s && row < rows) {
                    shared[tid] = max(shared[tid], shared[tid + s]);
                }
                __syncthreads();
            }

            // Write result to global memory
            if (tid == 0 && row < rows) {
                output[row * gridDim.x + blockIdx.x] = shared[0];
            }
        }
    } else {
        // Bounds-check for out-of-bounds access
        __syncthreads();
    }

    // Introduce out-of-bounds write by shifting the index by +1
    if (row < rows) {
        output[row * gridDim.x + blockIdx.x + 1] = shared[0];
    }
}
