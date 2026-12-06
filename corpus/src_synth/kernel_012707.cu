// task: Sparse matrix-vector multiply (CSR, float, y=A*x, using `__threadfence` for inter-block synchronization)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: csr row ptrs, Ac: csr col idxs, Av: csr vals, x: input vector, y: output vector
// bounds: A and Ac are 1-based (1<=i<=num_rows), Ax is 0-based (0<=j<row_len)
// launch: num_blocks = ceil(num_rows / block_size_y)

__device__ __forceinline__ void atomicAddWithFence(float* dest, float value) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < 1024) { // Assuming shared memory size is at least 1KB
        extern __shared__ float sdata[];
        sdata[tid] = value;
        __syncthreads();
        for (int s = 1; s < blockDim.x; s *= 2) {
            if (tid >= s) {
                sdata[tid - s] += sdata[tid];
            }
            __syncthreads();
        }
        if (tid == 0) {
            atomicAdd(dest, sdata[0]);
        }
    } else {
        *dest += value;
    }
}

extern "C" __global__ void kernel_entry(const int* A, const int* Ac, const float* Av, const float* x, float* y, int num_rows, int block_size_y) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row >= num_rows) return;

    __shared__ float partial_sum[256];
    partial_sum[threadIdx.x] = 0.0f;
    __syncthreads();

    float sum = 0.0f;
    int start = A[row] - 1;
    int end = (row == num_rows - 1) ? Ac[num_rows] : A[row + 1] - 1;

    for (int j = start; j < end; ++j) {
        sum += Av[j] * x[Ac[j] - 1];
    }

    partial_sum[threadIdx.x] = sum; // Injected WAW race: write without atomicity
    __syncthreads();

    if (threadIdx.x == 0) {
        y[row] = partial_sum[0];
    }
}
