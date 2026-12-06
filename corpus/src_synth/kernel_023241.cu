// task: 2D Simpson's 1/3 Rule for double cosine product (cos(x)*cos(y)) on a grid with shared memory reduction with vector loads
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x_start: start of x range, step_x: step size in x, y_start: start of y range, step_y: step size in y, num_points_x: number of points in x, num_points_y: number of points in y, result_out: output pointer for the result
// bounds: 0 <= x_start < 2*pi, 0 <= y_start < 2*pi, step_x > 0, step_y > 0, num_points_x > 1, num_points_y > 1, result_out != NULL
// launch: (num_points_x + 3) / 4 * (num_points_y + 3) / 4

__device__ float cos_product(float x, float y) {
    return cosf(x) * cosf(y);
}

extern "C" __global__ void kernel_entry(float x_start, float step_x, float y_start, float step_y, int num_points_x, int num_points_y, float* result_out) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Shared memory for the grid-stride loop
    extern __shared__ float shared[];
    float partial_sum = 0.0f;

    long long i_base = static_cast<long long>( blockIdx.x ) * blockDim.x + tx;
    long long j_base = static_cast<long long>( blockIdx.y ) * blockDim.y + ty;

    // Bounds check for the grid-stride loop
    if (i_base < num_points_x && j_base < num_points_y) {
        float x = static_cast<float>(x_start + i_base * step_x);
        float y = static_cast<float>(y_start + j_base * step_y);

        partial_sum += cos_product(x, y);

        // Apply Simpson's 1/3 rule
        if (i_base % 4 == 0 && j_base % 4 == 0) {
            partial_sum *= 8.0f;
        } else if ((i_base % 4 == 2 || i_base % 4 == 6) && (j_base % 4 == 2 || j_base % 4 == 6)) {
            partial_sum *= 16.0f;
        } else {
            partial_sum *= 4.0f;
        }
    }

    __syncthreads();

    // Reduce the partial sums in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s) {
            partial_sum += shared[tx + s];
        }
        __syncthreads();
    }

    // Write the result to global memory from one thread
    if (tx == 0 && ty == 0) {
        atomicAdd(result_out, partial_sum);
    }
}
