// task: Accumulate overlap matrix elements into a global matrix using atomicAdd for sums.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x (input vector), y (output matrix)
// bounds: x and y are allocated with sufficient size
// launch: gridDim.x * blockDim.x >= length(x) * length(y)
extern "C" __global__ void kernel_entry(const float* x, float* y, int length_x, int length_y) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length_x * length_y) {
        int row = idx / length_y;
        int col = idx % length_y;
        atomicAdd(&y[row * length_y + col], x[idx]);
    }
}
