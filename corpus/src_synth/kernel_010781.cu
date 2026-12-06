// task: Calculate standard deviation of payoffs (double, vector reduction)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data: pointer to input data array [N], mean_value: precomputed mean value of input data
// bounds: N > 0
// launch: grid-stride loop, each thread computes partial sum and count in shared memory, then reduces across blocks

__device__ double square(double x) {
    return x * x;
}

extern "C" __global__ void kernel_entry(const double* input_data, double mean_value, double* output_result) {
    const int N = 1024; // Example size, should be a multiple of blockDim.x
    extern __shared__ double shared_sum[];
    extern __shared__ int shared_count[];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    double partial_sum = 0.0;
    int partial_count = 0;

    if (idx < N) {
        double deviation = input_data[idx] - mean_value;
        partial_sum += square(deviation);
        partial_count += 1;
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
            shared_count[threadIdx.x] += shared_count[threadIdx.x + s];
        }
        __syncthreads();
    }

    // WAW data race vulnerability injected here
    output_result[blockIdx.x] = shared_sum[0]; // Removed the guard
    output_result[N / blockDim.x + blockIdx.x] = shared_count[0]; // Removed the guard
}
