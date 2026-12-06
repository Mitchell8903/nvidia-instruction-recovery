// task: Compute trace RMS amplitude over window, double precision, shared memory reduction
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: double pointer to 2D array, window_size: int, stride: int
// bounds: input is at least (blockDim.x * gridDim.x) x stride elements
// launch: blockDim.x * gridDim.x <= 1024

extern "C" __global__ void kernel_entry(const double* input, int window_size, int stride) {
    const long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    const long long global_idx = tid * stride;

    if (global_idx >= window_size) return;

    __shared__ double shared_data[128];

    int idx = threadIdx.x;
    double sum = 0.0;

    while (idx < window_size) {
        sum += input[global_idx + idx] * input[global_idx + idx]; // oob_read here
        idx += blockDim.x;
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        __syncthreads();
        if (idx - s < window_size) {
            sum += shared_data[idx - s];
        }
    }

    shared_data[threadIdx.x] = sum;
    __syncthreads();

    if (threadIdx.x == 0) {
        double result = 0.0;
        for (int i = 0; i < blockDim.x && i < window_size; ++i) {
            result += shared_data[i];
        }
        result /= window_size;
        result = sqrt(result);
        // Output the result to a global memory or another array
    }
}
