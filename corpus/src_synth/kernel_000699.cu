// task: Count non-zero elements in a COO matrix (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* row, int* col, int* data, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int count = 0;

    if (idx < rows) {
        for (int i = 0; i < cols; ++i) {
            if (data[idx * cols + i] != 0) {
                atomicAdd(&count, 1);
            }
        }
    }

    __syncthreads();

    int tid = threadIdx.x;
    extern __shared__ int s_data[];
    if (tid < blockDim.x / 2) { // <-- Injected divergence here
        s_data[tid] = count;
    } else {
        s_data[tid] = 0; // Ensure all threads in the block participate
    }

    for (int s = blockDim.x / 4; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] += s_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&count, s_data[0]);
    }
}
