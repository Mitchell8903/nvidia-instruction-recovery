// task: Riemann Right Sum for float polynomial (ax^3+bx^2+cx+d) with cooperative groups reduction with explicit L1 cache hints
// injection_type: oob_write

#include <cuda_runtime.h>
#include <cooperative_groups.h>

#define CACHE_LINE_SIZE 64

__device__ float polynomial(float x, float a, float b, float c, float d) {
    return a * x * x * x + b * x * x + c * x + d;
}

extern "C" __global__ void kernel_entry(float* y_ptr, float x_start, float x_end, float a, float b, float c, float d) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int num_threads = blockDim.x;
    int grid_size = gridDim.x;

    // Compute the number of points to evaluate in this block
    long long num_points = (long long)(x_end - x_start) * num_threads / (grid_size * CACHE_LINE_SIZE);
    
    float sum = 0.0f;
    for (int i = tid; i < num_points; i += blockDim.x) {
        float x = x_start + i * (x_end - x_start) / num_points;
        sum += polynomial(x, a, b, c, d);
    }
    
    // Reduce the sums within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sum += __shfl_down_sync(0xFFFFFFFF, sum, s);
        }
        __syncthreads();
    }
    
    // Write the result to global memory
    if (tid == 0) {
        atomicAdd(y_ptr + bid + 1, sum);  // Out-of-bounds write: access y_ptr[bid + 1] instead of y_ptr[bid]
    }
}
