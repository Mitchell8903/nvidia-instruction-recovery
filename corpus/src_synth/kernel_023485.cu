// task: Trapezoidal Rule for double semicircle top half (sqrt(1-x^2)) with shared memory reduction with vector loads
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_start: starting x value, step_size: size of each interval, num_points: number of points in the grid
// bounds: 0 <= x_start < 1, step_size > 0, num_points > 0
// launch: 1 block with 256 threads

extern "C" __global__ void kernel_entry(double x_start, double step_size, int num_points, double *result) {
    extern __shared__ double shared_data[];

    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long local_idx = threadIdx.x;

    if (global_idx >= num_points) return;

    double x = x_start + global_idx * step_size;
    double y = sqrt(1 - x * x);
    double trapezoid_area = 0.5 * step_size * (y + y);

    shared_data[local_idx] = trapezoid_area;
    __syncthreads();

    if (threadIdx.x % 2 == 0) { // divergent_thread
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (local_idx < s) {
                shared_data[local_idx] += shared_data[local_idx + s];
            }
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_data[0]);
    }
}
