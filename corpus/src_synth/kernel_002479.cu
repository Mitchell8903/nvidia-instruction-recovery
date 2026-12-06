// task: Prepare 2D float2 data for column-major IFFT processing (transpose)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data - input 2D float2 data in row-major order, size - gridDim.x * blockDim.x * gridDim.y * blockDim.y
// bounds: size is non-zero
// launch: gridDim and blockDim are powers of two, block size <= 1024

extern "C" __global__ void kernel_entry(float2* data, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float2 value = data[idx];
    int row = idx / gridDim.y;
    int col = idx % gridDim.y;

    // Removed __syncthreads()
    int newIdx = row * blockDim.y + col;
    data[newIdx] = make_float2(value.y, value.x);
}
