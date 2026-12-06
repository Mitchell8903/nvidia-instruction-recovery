// task: Solve linear system Ax=b for small dense float matrix (after LU decomposition).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - input matrix, x - output vector, b - input vector, lu - LU decomposition of A, piv - pivot array
// bounds: A is n x n, x and b are n elements, lu is n x n, piv is n elements
// launch: gridDim.x = (n + blockDim.x - 1) / blockDim.x
extern "C" __global__ void kernel_entry(float* A, float* x, const float* b, const float* lu, const int* piv, int n) {
    __shared__ float shared_lu[256];
    __shared__ int shared_piv[128];

    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        x[row] = b[piv[row]]; // OOB READ: change from piv[row] to piv[row + 1]
        for (int i = 0; i < row; ++i) {
            x[row] -= lu[row * n + i] * x[i];
        }
        shared_lu[threadIdx.x] = lu[row * n + row];
        shared_piv[threadIdx.x] = piv[row];

        __syncthreads();

        for (int j = threadIdx.x + 1; j < row; ++j) {
            if (j % blockDim.x == threadIdx.x) {
                float sum = 0.0f;
                for (int k = 0; k < row; ++k) {
                    sum += shared_lu[k] * x[k];
                }
                __syncthreads();
                x[j] -= sum;
            }
        }
    }
}
