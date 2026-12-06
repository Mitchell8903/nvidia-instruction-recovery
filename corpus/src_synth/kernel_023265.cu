// task: Riemann Left Sum for double Lorentzian function (1/(1+x^2)) with global atomic sum with explicit L1 cache hints
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x_start: start of the interval, x_end: end of the interval, num_intervals: number of intervals for the sum
// bounds: x_start < x_end, num_intervals > 0
// launch: grid size * block size = num_intervals

extern "C" __global__ void kernel_entry(double* output, double x_start, double x_end, int num_intervals) {
    extern __shared__ double cache[];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_intervals) return;

    double step = (x_end - x_start) / num_intervals;
    double x = x_start + index * step;
    double value = 1.0 / (1.0 + x * x);

    cache[threadIdx.x] = value; // Remove the __syncthreads() here
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            cache[threadIdx.x] += cache[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(output, cache[0]);
    }
}
