// task: Simpson's 1/3 Rule for double exponential function (exp(x)) with global atomic sum with vector loads
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ double f(double x) {
    return exp(x);
}

extern "C" __global__ void kernel_entry(const double* x_data, const double* y_data, int n, double* result) {
    extern __shared__ double sdata[];
    double sum = 0.0;

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < n) {
        sum += f(x_data[tid]) * y_data[tid];
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads(); // Divergent thread bug
        if (tid < s) {
            sum += sdata[tid + s];
        }
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, sum);
    }
}
