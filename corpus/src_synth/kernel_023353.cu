// task: Batched Midpoint Rule for double x squared (x^2) for batched intervals, using shared memory for per-batch partial sums
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   x_start: start of each interval, x_end: end of each interval, n_points: number of points in each interval, output: array to store results
// bounds: x_start and x_end are of type double, n_points is int, output is a pointer to double. All arrays have the same length.
// launch: Grid stride loop over intervals, shared memory for partial sums

__device__ __forceinline__ double compute_midpoint(double start, double end, int points) {
    double step = (end - start) / (points - 1);
    double sum = 0.0;
    for (int i = 0; i < points; ++i) {
        double x = start + i * step;
        sum += x * x;
    }
    return sum * step;
}

extern "C" __global__ void kernel_entry(const double* x_start, const double* x_end, int* n_points, double* output, int batch_size) {
    extern __shared__ double sdata[];

    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int bdimx = blockDim.x;

    int i = bid * bdimx + tid;
    if (i >= batch_size) return;

    double partial_sum = 0.0;
    if (i < batch_size) {
        partial_sum = compute_midpoint(x_start[i], x_end[i], n_points[i]);
    }

    sdata[tid] = partial_sum;
    __syncthreads();

    int s = bdimx / 2;
    while (s > 0) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
        s >>= 1;
    }

    if (tid == 0) {
        output[bid] = sdata[0]; // Out-of-bounds write here
    }
}
