// task: BSR SpMV for float with texture memory for x
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - csr matrix in device memory, values of type float, size [nnz]
//         rowPtrA - csr matrix row pointer in device memory, indices of type int, size [n+1]
//         colIdxA - csr matrix column index in device memory, indices of type int, size [nnz]
//         x - input vector in global memory, values of type float, size [n]
//         y - output vector in global memory, values of type float, size [n]
// bounds: n > 0, nnz > 0, rowPtrA[0] == 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(
    const float* A,
    const int* rowPtrA,
    const int* colIdxA,
    const float* x,
    float* y
) {
    const int tid = threadIdx.x;
    const int n = gridDim.x * blockDim.x;

    extern __shared__ float s_y[];

    // Initialize shared memory
    if (tid < n) {
        s_y[tid] = 0.0f;
    }
    __syncthreads();

    // Compute y[i] = A[i, :] * x
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        for (int k = rowPtrA[i]; k < rowPtrA[i + 1]; ++k) {
            s_y[i] += A[k] * x[colIdxA[k]];
        }
    }

    __syncthreads();

    // Reduce shared memory to global memory
    if (tid % warpSize == 0) {
        for (int stride = warpSize / 2; stride > 0; stride /= 2) {
            s_y[tid] += s_y[tid + stride];
        }
    }

    __syncthreads();

    // Write result to global memory
    if (tid < blockDim.x) {
        y[blockIdx.x * blockDim.x + tid] = s_y[tid];
    }
}
