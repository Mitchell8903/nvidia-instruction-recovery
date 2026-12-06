// task: Fused mean and variance calculation for float32 (row-wise)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input_data - input array of floats (size is N*M)
// bounds: N > 0, M > 0
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x >= 1

__device__ void safeAdd(float* result, float value) {
    *result += value;
}

extern "C" __global__ void kernel_entry(const float* input_data, float* mean_output, float* variance_output, int N, int M) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    float sum = 0.0f;
    for (int col = 0; col < M; ++col) {
        sum += input_data[row * M + col];
    }

    __shared__ float shared_sum;
    if (threadIdx.x == 0) shared_sum = sum;
    
    // Remove or comment out the following __syncthreads()
    // __syncthreads();

    if (threadIdx.x == 0) {
        mean_output[row] = shared_sum / M;

        float variance_sum = 0.0f;
        for (int col = 0; col < M; ++col) {
            variance_sum += (input_data[row * M + col] - mean_output[row]) * (input_data[row * M + col] - mean_output[row]);
        }
        variance_output[row] = variance_sum / M;
    }
}
