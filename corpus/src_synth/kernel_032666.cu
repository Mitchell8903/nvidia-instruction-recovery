// task: Feature vector standardization (float, mean and std dev)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input feature vectors, n - number of vectors, d - dimensionality
// bounds: data is allocated with at least n*d elements
// launch: grid stride loop over vectors, block size determines vector length

extern "C" __global__ void kernel_entry(float* data, int n, int d) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    float sum_squares = 0.0f;
    __shared__ float shared_data[256];
    
    for (int i = 0; i < d; ++i) {
        const int element_idx = idx * d + i;
        // Introduce out-of-bounds read
        sum += data[element_idx + 1]; 
        sum_squares += data[element_idx + 1] * data[element_idx + 1];

        __syncthreads();
    }

    shared_data[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    sum = shared_data[0];

    shared_data[threadIdx.x] = sum_squares;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    sum_squares = shared_data[0];

    const int mean = sum / n;
    const float std_dev = sqrtf(sum_squares / n - mean * mean);

    for (int i = 0; i < d; ++i) {
        const int element_idx = idx * d + i;
        if (element_idx >= n * d) return;

        data[element_idx] = (data[element_idx] - mean) / std_dev;
    }
}
