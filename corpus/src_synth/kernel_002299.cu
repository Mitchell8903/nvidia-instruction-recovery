// task: Compute 1D batched R2C float FFT with input data normalization (mean and stddev)
// injection_type: oob_write

// args:   input_data: [N], output_data: [N/2+1]
// bounds: N must be a power of two
// launch: gridDim.x = ceil(N / blockDim.x), blockDim.x <= N

#include <cuda_runtime.h>

__device__ __forceinline__
float mean(float *data, int N) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        sum += data[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sum /= N;
    }
    return sum;
}

__device__ __forceinline__
float stddev(float *data, int N, float mean) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float diff = data[i] - mean;
        sum += diff * diff;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        sum /= N;
        sum = sqrtf(sum);
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *input_data, float *output_data, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N) return;

    // Normalize input data
    float mean_val = mean(input_data, N);
    float stddev_val = stddev(input_data, N, mean_val);

    __syncthreads();

    if (stddev_val > 0.0f) {
        output_data[idx + 1] = (input_data[idx] - mean_val) / stddev_val; // OOB WRITE
    } else {
        output_data[idx] = input_data[idx];
    }
}
