// task: Column-wise min reduction of 2D double matrix
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_matrix - input 2D matrix of doubles, n - number of rows, m - number of columns
// bounds: n > 0, m > 0
// launch: (blockDim.x * gridDim.x >= n) && (blockDim.y * gridDim.y >= m)

__device__ double min_reduce(double* block_min) {
    __shared__ double s_data[256];
    int tid = threadIdx.x;
    s_data[tid] = 0.0;
    if (tid < blockDim.x) {
        s_data[tid] = block_min[tid];
    }
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_data[tid] = min(s_data[tid], s_data[tid + s]);
        }
        __syncthreads();
    }
    return s_data[0];
}

extern "C" __global__ void kernel_entry(double* d_matrix, double* d_result, int n, int m) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n) {
        double min_val = 1.7976931348623157e+308; // positive infinity
        for (int col = 0; col < m; ++col) {
            double value = d_matrix[row + col * n];
            if (value < min_val) {
                min_val = value;
            }
        }
        __shared__ double block_min[256];
        int tid = threadIdx.x % blockDim.x;
        block_min[tid] = min_val;
        __syncthreads();
        
        // Introduce barrier divergence
        if (tid < 128) {
            min_val = min_reduce(block_min);
        }
        __syncthreads(); // This barrier will cause divergence
        
        if (tid == 0) {
            d_result[blockIdx.x] = min_val;
        }
    }
}
