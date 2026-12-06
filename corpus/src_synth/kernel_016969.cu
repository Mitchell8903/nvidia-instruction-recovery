// task: Update 2D GoL next state (B3/S23) for `int8` cells, explicitly using `__restrict__` pointers for input/output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   in: input grid, out: output grid, width: grid width, height: grid height
// bounds: in and out grids must be at least width x height + 2 in each dimension
// launch: minimum dim3(1), maximum dim3(INT_MAX)

__device__ __forceinline__ int8_t getCell(__restrict__ const int8_t* in, int row, int col, int width) {
    if (row < 0 || row >= width || col < 0 || col >= width)
        return 0;
    return in[row * width + col];
}

extern "C" __global__ void kernel_entry(__restrict__ const int8_t* in, __restrict__ int8_t* out, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height || col >= width)
        return;

    int sum = getCell(in, row - 1, col - 1, width) +
              getCell(in, row - 1, col, width) +
              getCell(in, row - 1, col + 1, width) +
              getCell(in, row, col - 1, width) +
              getCell(in, row, col + 1, width) +
              getCell(in, row + 1, col - 1, width) +
              getCell(in, row + 1, col, width) +
              getCell(in, row + 1, col + 1, width);

    if (in[row * width + col] == 1 && (sum == 2 || sum == 3))
        out[row * width + col] = 1;
    else if (in[row * width + col] == 0 && sum == 3)
        out[row * width + col] = 1;
    else
        out[row * width + col] = 0;

    __syncthreads(); // Introduce barrier divergence
}
