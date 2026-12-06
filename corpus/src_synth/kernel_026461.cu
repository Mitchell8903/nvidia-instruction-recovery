// task: Calculate 2D integral of $f(x,y)=\sin(x)\cos(y)$ using PCG32 RNG, per-block shared state, and shared memory float reduction, with `__vcmpsf` for float vector ops.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x_start, y_start, grid_size_x, grid_size_y - bounds of the 2D space to integrate over
// bounds: grid_size_x and grid_size_y are positive integers
// launch: (grid_size_x + blockDim.x - 1) / blockDim.x blocks in x direction
//         (grid_size_y + blockDim.y - 1) / blockDim.y blocks in y direction

extern "C" __global__ void kernel_entry(float* result, float x_start, float y_start, int grid_size_x, int grid_size_y) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;

    // Shared memory for partial sums
    __shared__ float shared_sum[16];

    // Initialize shared memory
    shared_sum[tx] = 0.0f;
    __syncthreads();

    // Compute indices in global grid
    long long x_global = static_cast<long long>(x_start) + bx * blockDim.x + tx;
    long long y_global = static_cast<long long>(y_start) + by * blockDim.y + ty;

    // Bounds check
    if (x_global >= grid_size_x || y_global >= grid_size_y) {
        return;
    }

    // Calculate f(x, y)
    float x_val = __sinf(static_cast<float>(x_global));
    float y_val = __cosf(static_cast<float>(y_global));
    float f_xy = x_val * y_val;

    // Accumulate in shared memory
    atomicAdd(&shared_sum[tx], f_xy);
    __syncthreads();

    // Reduce within block using shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s) {
            shared_sum[tx] += shared_sum[tx + s];
        }
        __syncthreads();
    }

    // Write partial sum to global memory from thread 0 of each block
    if (tx == 0) {
        atomicAdd(result, shared_sum[ty]); // Out-of-bounds write: ty can be equal to blockDim.y
    }
}
