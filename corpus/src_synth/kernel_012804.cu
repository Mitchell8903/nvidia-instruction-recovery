// task: Compute number of positive non-zero elements (CSR, int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data - input CSR data array, nrows - number of rows in the matrix, ncols - number of columns in the matrix
// bounds: data is a valid non-empty array with a structure suitable for sparse matrix representation.
// launch: 1D block configuration; grid size should be at least (nrows + blockDim.x - 1) / blockDim.x

__device__ int countNonZero(int data) {
    return data > 0;
}

extern "C" __global__ void kernel_entry(const int* data, long long nrows, long long ncols, int* result) {
    __shared__ int shared_data[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nrows) {
        shared_data[tid] = countNonZero(data[idx]);
    } else {
        shared_data[tid] = 0;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        *result = shared_data[0]; // Injected WAW data race here
    }
}
