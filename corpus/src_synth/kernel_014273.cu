// task: 3D forward Db2 DWT X-slice processing (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* input: Input data in global memory.
// bounds: input size must be a power of two along each dimension.
// launch: 1D grid, 2D block (threads per block = 32 * 4)

extern "C" __global__ void kernel_entry(float* input) {
    int idx_x = blockIdx.x * blockDim.x + threadIdx.x;
    int idx_y = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx_x >= blockDim.x || idx_y >= blockDim.y) return;

    // Ensure indices are within the bounds of the input data
    long long idx = idx_y * gridDim.x * blockDim.x + idx_x;

    // Perform Db2 DWT X-slice processing
    float a = input[idx];
    float b = input[idx + blockDim.x];
    float c = input[idx + 2 * blockDim.x];

    if (threadIdx.x < blockDim.x / 2) {
        float d = (a - c) / 2.0f;
        float e = (a + c) / 2.0f;

        input[idx] = e;
        input[idx + blockDim.x] = d;
    }

    __syncthreads(); // Barrier divergence introduced here
}
