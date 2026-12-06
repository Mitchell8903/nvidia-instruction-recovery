// task: Gaussian Quadrature (2-point) for double Gaussian-like function (exp(-x^2)) with cooperative groups reduction nodes/weights from constant memory
// injection_type: war_data_race

#include <cuda_runtime.h>

__constant__ double weights[2];
__constant__ double nodes[2];

extern "C" __global__ void kernel_entry(double* output, const double* input, int N) {
    extern __shared__ double s_data[];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long stride = gridDim.x * blockDim.x;

    s_data[threadIdx.x] = 0.0;

    for (long long i = tid; i < N; i += stride) {
        double x = input[i];
        s_data[threadIdx.x] += weights[0] * exp(-nodes[0] * x * x) + weights[1] * exp(-nodes[1] * x * x);
    }

    // Removed __syncthreads() here
    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x < 32) {
        atomicAdd(&output[blockIdx.x], s_data[threadIdx.x]);
    }
}
