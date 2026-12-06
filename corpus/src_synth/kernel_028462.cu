// task: Apply Layer Normalization to a float embedding vector (mean/var over embedding dim)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input - input embedding vector of shape [batch_size, embed_dim], 
//        output - output tensor of shape [batch_size, embed_dim], 
//        gamma - layer normalization scale factor, 
//        beta - layer normalization shift factor, 
//        eps - small constant to avoid division by zero
// bounds: batch_size > 0, embed_dim > 0
// launch: grid-stride loop over each element in the embedding vector

__device__ float mean(float* data, int size) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sum += data[i];
    }
    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    
    int s = blockDim.x >> 1;
    while (s > 0) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
        s >>= 1;
    }
    return shared_sum[0] / size;
}

__device__ float var(float* data, int size, float mean) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        sum += (data[i] - mean) * (data[i] - mean);
    }
    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    
    int s = blockDim.x >> 1;
    while (s > 0) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
        s >>= 1;
    }
    return shared_sum[0] / size;
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* gamma, const float* beta, int batch_size, int embed_dim, float eps) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * embed_dim) return;

    int row = idx / embed_dim;
    int col = idx % embed_dim;

    __shared__ float shared_input[256];
    shared_input[threadIdx.x] = input[row * embed_dim + col];

    // Remove the syncthreads here to introduce a WAR race
    // __syncthreads();

    float mean_val = mean(shared_input, embed_dim);
    float var_val = var(shared_input, embed_dim, mean_val);

    output[row * embed_dim + col] = gamma[col] * (shared_input[threadIdx.x] - mean_val) / sqrt(var_val + eps) + beta[col];
}
