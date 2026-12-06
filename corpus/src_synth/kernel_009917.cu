// task: Deconvolute MS1 data using a maximum likelihood approach in `double` precision (double, iterative, batched)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input_data (pointer to double), kernel (pointer to double), output_data (pointer to double)
// bounds: input_data[0:N-1], kernel[0:M-1], N > M, stride > 0, batch_size > 0
// launch: gridDim.x * blockDim.x >= N / stride

extern "C" __global__ void kernel_entry(double* input_data, double* kernel, double* output_data, int N, int M, int stride, int batch_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int batch_idx = idx / stride;
        double sum = 0.0;
        for (int i = 0; i < M; ++i) {
            if (idx - i >= 0 && idx - i < N) {
                output_data[batch_idx * stride + idx] = input_data[(batch_idx * stride) + idx - i] * kernel[i]; // WAW race here
            }
        }
    }
}
