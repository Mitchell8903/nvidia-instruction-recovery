// task: Evaluate 2D integral of $f(x,y)=x y$ using XORShift64 RNG, per-thread state, and atomic double sum, with precomputed transform matrix in shared memory.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   x_min: lower bound of integration in x
//         x_max: upper bound of integration in x
//         y_min: lower bound of integration in y
//         y_max: upper bound of integration in y
//         n:     number of samples per dimension
// bounds: x_min, x_max, y_min, y_max are finite and x_min < x_max, y_min < y_max
// launch: gridDim.x * blockDim.x >= n and gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(double* result_ptr,
                                        double* transform_matrix,
                                        const int* x_min,
                                        const int* x_max,
                                        const int* y_min,
                                        const int* y_max,
                                        const int* n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= *n || idy >= *n) return;

    double x, y, dx, dy, f_xy;
    dx = (*x_max - *x_min) / *n;
    dy = (*y_max - *y_min) / *n;

    x = *x_min + idx * dx + dx * 0.5;
    y = *y_min + idy * dy + dy * 0.5;

    f_xy = __ldg(transform_matrix + 0) * x * y + 
           __ldg(transform_matrix + 1) * x * y +
           __ldg(transform_matrix + 2) * x * y;

    if (threadIdx.x % 2 == 0) { // Divergent thread path
        atomicAdd(result_ptr, dx * dy * f_xy);
    }

    __syncthreads(); // Barrier inside the diverging branch

    // The following code will not be executed by all threads if threadIdx.x % 2 != 0
}
