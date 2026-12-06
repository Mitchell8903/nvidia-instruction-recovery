// task: Batched matrix transpose and copy for float32
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   out: output matrix, in: input matrix, rows: number of rows, cols: number of columns
// bounds: rows > 0, cols > 0, out and in point to valid memory with enough space for transpose
// launch: grid size (rows, cols), block size (1, 1)
extern "C" __global__ void kernel_entry(float* out, const float* in, int rows, int cols) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;
    long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        long long in_idx = row * cols + col;
        long long out_idx = col * rows + row;
        out[out_idx] = in[in_idx];  // Plain write instead of atomic operation
    }
}
