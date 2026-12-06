// task: Search `int` array for a target in a column-major matrix using coalesced access
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   arr - input 2D array (column-major), target - int to search, m - rows, n - cols
// bounds: arr is allocated with size m*n, m and n are positive integers
// launch: minimum block size 1x1, multiple blocks per row

__device__ void load_shared(int* shared, const int* global, int tid, int row, int col, int stride) {
    if (tid < stride) {
        shared[tid] = global[row * stride + col];
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(const int* arr, int target, int m, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= m || col >= n) return; // Bounds check

    const int stride = gridDim.x * blockDim.x; // Number of columns per block
    __shared__ int shared_col[256]; // 256 elements to cover up to 256 threads

    load_shared(shared_col, arr, threadIdx.x, row, col, stride);

    if (shared_col[threadIdx.x] == target) {
        // Target found, perform reduction or mark the result
        __syncthreads(); // Ensure all threads have loaded their values
        int found = 1;
        for (int i = blockDim.x / 2; i > 0; i /= 2) {
            if (threadIdx.x < i && shared_col[threadIdx.x] == target) {
                shared_col[threadIdx.x] += shared_col[threadIdx.x + i];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            // Write result to global memory or shared memory
            atomicAdd((int*)shared_col, found);
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x < blockDim.x / 2) {
        __syncthreads(); // Divergent thread skips this barrier
    }
}
