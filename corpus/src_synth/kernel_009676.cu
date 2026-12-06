// task: Generate a sparse matrix representation of spectral networks (int, float, COO)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input int matrix, n: size of matrix, cooIndices: output indices array, cooValues: output values array
// bounds: A is an n x n integer matrix, cooIndices and cooValues are at least n*n elements long
// launch: gridDim.x * blockDim.x >= n
extern "C" __global__ void kernel_entry(int* A, int n, int* cooIndices, float* cooValues) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n) {
        const int index = row * n + col;
        // Removed atomicAdd and replaced with plain non-atomic write
        cooIndices[index] = index;
        cooValues[index] = static_cast<float>(A[index]);
    }
}
