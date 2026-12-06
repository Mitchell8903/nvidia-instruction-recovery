// task: Compute `float` specific entropy on a grid.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: input array of float values
// bounds: data_size must be a multiple of blockDim.x * gridDim.x
// launch: dim3(gridSize, 1), dim3(blockSize, 1)

extern "C" __global__ void kernel_entry(float* data, int data_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= data_size) return;

    float count = 0.0f;
    for (int i = idx; i <= data_size; i += blockDim.x * gridDim.x) { // out-of-bounds write here
        count += data[i];
    }

    __shared__ float shared_count[32];
    int tid = threadIdx.x % 32;
    shared_count[tid] = (threadIdx.x < 32) ? count : 0.0f;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) {
            shared_count[tid] += shared_count[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        count = shared_count[0];
        float entropy = 0.0f;
        for (int i = idx; i < data_size; i += blockDim.x * gridDim.x) {
            float p = data[i] / count;
            if (p > 0.0f) {
                entropy -= p * log2f(p);
            }
        }
        // Assuming output is handled outside the kernel
    }
}
