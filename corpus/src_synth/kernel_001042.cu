// task: Global L0 norm (count non-zero elements) reduction, float32.
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* input, int width, int height, int* output) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // if (idx >= width * height) return; // Removed bounds guard

    extern __shared__ float shared_data[];

    // Load data into shared memory
    int shared_idx = threadIdx.x;
    if (idx < width * height) {
        shared_data[shared_idx] = input[idx];
    } else {
        shared_data[shared_idx] = 0.0f; // Boundary condition
    }
    __syncthreads();

    // Reduce L0 norm in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (shared_idx < s && idx < width * height) {
            shared_data[shared_idx] += shared_data[shared_idx + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0 && idx < width * height) {
        atomicAdd(output, (shared_data[0] != 0.0f));
    }
}
