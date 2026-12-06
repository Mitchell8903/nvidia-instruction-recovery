// task: Reverse order of elements in each column of a float matrix
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   matrix - input/output matrix of floats, size - number of columns in the matrix
// bounds: 0 <= col < size for accessing columns
// launch: grid.x = (size + blockDim.x - 1) / blockDim.x, block.x = min(size, blockDim.x)

__device__ void swap(float* a, float* b) {
    float temp = *a;
    *a = *b;
    *b = temp;
}

extern "C" __global__ void kernel_entry(float* matrix, int size) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < size) {
        for (int i = 0; i < blockDim.x / 2; ++i) {
            swap(&matrix[col * blockDim.x + i], &matrix[col * blockDim.x + blockDim.x - i - 1]);
            __syncthreads(); // Missing barrier here
        }
    }
}
