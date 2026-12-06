// task: Compute mean of features per class (for discriminant analysis, float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   data - input feature vectors, n_samples x n_features float
//         labels - class labels for each sample, n_samples int
//         means - output array to store mean features per class, n_classes x n_features float
// bounds: n_samples > 0, n_features > 0, n_classes > 0
// launch: threadsPerBlock = (n_features + 31) / 32 * 32, gridDim = ((n_samples * n_classes + threadsPerBlock - 1) / threadsPerBlock)
extern "C" __global__ void kernel_entry(float* data, int* labels, float* means, int n_samples, int n_features, int n_classes) {
    extern __shared__ float s_data[];

    int class_id = blockIdx.x;
    int feature_id = threadIdx.x;

    if (feature_id >= n_features) return;

    long long sample_idx = blockIdx.y * blockDim.x + threadIdx.x;
    float local_mean = 0.0f;
    int count = 0;

    while (sample_idx < n_samples) {
        if (labels[sample_idx] == class_id) {
            __syncthreads();
            s_data[threadIdx.x] = data[sample_idx * n_features + feature_id];

            for (int i = 0; i <= threadIdx.x; ++i) {
                local_mean += s_data[i];
            }
            count++;
        }

        sample_idx += blockDim.x * gridDim.y;
    }

    if (threadIdx.x == 0) {
        means[class_id * n_features + feature_id] = local_mean / count;
    }
}
