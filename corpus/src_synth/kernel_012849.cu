// task: Matrix copy with 2D shared memory cache
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   src_ptr (input matrix), dest_ptr (output matrix), rows, cols
// bounds: rows > 0, cols > 0
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y >= cols

extern "C" __global__ void kernel_entry(float* src_ptr, float* dest_ptr, int rows, int cols) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    extern __shared__ float shared_cache[];

    if (row < rows && col < cols) {
        int src_idx = row * cols + col;
        shared_cache[threadIdx.y * blockDim.x + threadIdx.x] = src_ptr[src_idx];
        // Removed the syncthreads here

        int dest_idx = row * cols + col;
        dest_ptr[dest_idx] = shared_cache[threadIdx.y * blockDim.x + threadIdx.x];
    }
}
