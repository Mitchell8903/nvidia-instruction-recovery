// task: Compute coefficient of determination (R^2) for batched float regression models.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   y_true: pointer to true values (float), y_pred: pointer to predicted values (float), n_samples: number of samples in each batch, batch_size: number of batches
// bounds: y_true and y_pred are not null pointers; 0 <= n_samples <= 1024; 0 < batch_size <= 512
// launch: gridDim.x = (batch_size + blockDim.x - 1) / blockDim.x; blockDim.x is a power of two, up to 128

extern "C" __global__ void kernel_entry(float* y_true, float* y_pred, int n_samples, int batch_size)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_samples * batch_size) return;

    long long sample_idx = idx / n_samples;
    long long feature_idx = idx % n_samples;

    __shared__ float shared_y_true[128];
    __shared__ float shared_y_pred[128];

    shared_y_true[threadIdx.x] = y_true[idx];
    shared_y_pred[threadIdx.x] = y_pred[idx];

    // Removed the second __syncthreads()
    if (threadIdx.x < 128) {
        shared_y_true[threadIdx.x] = shared_y_true[threadIdx.x];
        shared_y_pred[threadIdx.x] = shared_y_pred[threadIdx.x];
    }

    // Removed the second __syncthreads()
}
