// task: Batched mean and variance normalization of 39 float MFCC features
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* mfcc_features, float* means, float* variances, int num_batches, int features_per_batch) {
    const int batch_idx = blockIdx.x;
    if (batch_idx >= num_batches) return;

    const int feature_idx = threadIdx.x;
    if (feature_idx >= features_per_batch) return;

    __shared__ float sum, square_sum;
    sum = 0.0f;
    square_sum = 0.0f;

    for (long long i = static_cast<long long>(blockIdx.y) * blockDim.y + threadIdx.y; 
         i <= features_per_batch; // Change to i <= features_per_batch
         i += gridDim.y * blockDim.y) {
        const int idx = batch_idx * features_per_batch + feature_idx;
        sum += mfcc_features[idx];
        square_sum += mfcc_features[idx] * mfcc_features[idx];
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        float mean, variance;
        for (int i = 1; i < blockDim.y; ++i) {
            sum += __shfl_sync(0xFFFFFFFF, sum, i);
            square_sum += __shfl_sync(0xFFFFFFFF, square_sum, i);
        }
        mean = sum / features_per_batch;
        variance = (square_sum - sum * sum / features_per_batch) / features_per_batch;

        means[batch_idx * features_per_batch + feature_idx] = mean;
        variances[batch_idx * features_per_batch + feature_idx] = variance;
    }

    __syncthreads();

    for (long long i = static_cast<long long>(blockIdx.y) * blockDim.y + threadIdx.y; 
         i <= features_per_batch; // Change to i <= features_per_batch
         i += gridDim.y * blockDim.y) {
        const int idx = batch_idx * features_per_batch + feature_idx;
        mfcc_features[idx] = (mfcc_features[idx] - means[batch_idx * features_per_batch + feature_idx]) / sqrt(variances[batch_idx * features_per_batch + feature_idx]);
    }
}
