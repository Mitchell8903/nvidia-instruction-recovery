// task: Matrix L1 norm (sum(|A[i][j]|)) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, m - number of rows, n - number of columns
// bounds: 0 <= i < m, 0 <= j < n
// launch: grid-stride loop with each thread processing one element

extern "C" __global__ void kernel_entry(float* A, int m, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (row >= m || col >= n) return;

    __shared__ float shared_sum[16]; // Assuming block size of 16x16 for simplicity
    float thread_sum = 0.0f;

    // Calculate L1 norm for the current element
    thread_sum = fabs(A[row * n + col]);

    // Reduce within block using shared memory
    int s = blockDim.x / 2;
    while (s > 0) {
        if (threadIdx.x < s) {
            thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, s);
        }
        s /= 2;
    }

    // Write the partial sum to shared memory
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    shared_sum[tid] = thread_sum; // Removed the conditional check and barrier

    __syncthreads();

    // Reduce across blocks
    for (int i = blockDim.y / 2; i > 0; i /= 2) {
        if (threadIdx.y < i && blockIdx.x == gridDim.x - 1) {
            shared_sum[threadIdx.y] += __shfl_down_sync(0xFFFFFFFF, shared_sum[threadIdx.y + i], i);
        }
        __syncthreads();
    }

    // Write the final result to global memory
    if (threadIdx.x == 0 && blockIdx.x == gridDim.x - 1) {
        A[gridDim.y * blockDim.y - 1] += shared_sum[0];
    }
}
