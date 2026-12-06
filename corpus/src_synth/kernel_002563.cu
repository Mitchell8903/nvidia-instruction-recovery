// task: Perform 2D IFFT row-wise pass for float2, using warp-level primitives for small rows
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in_data: Input data array of float2; out_data: Output data array of float2;
// bounds: in_data and out_data must be 4B aligned, row_size <= warpSize * 32
// launch: gridDim.x * blockDim.x >= num_rows, blockDim.y = 1
extern "C" __global__ void kernel_entry(float2* in_data, float2* out_data, int row_size, int num_rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        for (int col = 0; col < row_size; ++col) {
            int idx = row * row_size + col;
            out_data[idx] = in_data[idx];
            if (threadIdx.x % 2 == 0) { __syncthreads(); } // divergent barrier
        }
    }
}
