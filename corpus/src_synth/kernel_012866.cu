// task: Row-wise sum reduction of float matrix using shared memory
// injection_type: safe

#include <cuda_runtime.h>

// args:   matrix - input matrix of floats, rowsize - number of columns per row, cols - total number of columns
// bounds: matrix must be allocated with at least rowsize * cols float elements
// launch: gridDim.x >= (cols + rowsize - 1) / rowsize, blockDim.x >= rowsize

extern "C" __global__ void kernel_entry(float* matrix, int rowsize, int cols, float* result) {
    __shared__ float shared_mem[256];

    long long idx = blockIdx.y * (long long)rowsize + threadIdx.x;
    if (idx < cols) {
        shared_mem[threadIdx.x] = matrix[idx];
        __syncthreads();

        for (int s = rowsize / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                shared_mem[threadIdx.x] += shared_mem[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            result[blockIdx.y] = shared_mem[0];
        }
    }
}
