// task: Column-wise max reduction of float matrix using shared memory
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float max_reduce(float x, float y) {
    return (x > y) ? x : y;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height) {
    extern __shared__ float s_data[];

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = gridDim.x * blockDim.x;

    // Load data into shared memory
    if (idx < width * height) {
        s_data[threadIdx.x] = input[idx];
    } else {
        s_data[threadIdx.x] = -1.0f; // Fill with a sentinel value for out-of-bounds accesses
    }
    __syncthreads();

    // Perform reduction in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] = max_reduce(s_data[threadIdx.x], s_data[threadIdx.x + s]);
        }
        __syncthreads();
    }

    // Write the result for this block to global memory
    if (threadIdx.x == 0) {
        output[blockIdx.x] = s_data[0];
    }
}
