// task: Generate a reduced representation of MS spectra using PCA (float, matrix multiply, shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* ms_data,   // [N][M] - N samples, M features
    const float* pca_matrix,// [M][K] - PCA transformation matrix, K principal components
    float* output,         // [N][K] - Output reduced MS spectra
    int N,                 // Number of samples
    int M,                 // Number of features
    int K                  // Number of principal components
) {
    const int sample_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int component_idx = blockIdx.y * blockDim.y + threadIdx.y;

    if (sample_idx >= N || component_idx >= K) return;

    float result = 0.0f;
    __shared__ float shared_data[256];

    // Load data into shared memory
    for (int feature_idx = threadIdx.x; feature_idx < M; feature_idx += blockDim.x) {
        if (sample_idx < N) {
            shared_data[feature_idx] = ms_data[sample_idx * M + feature_idx];
        }
    }

    // Race condition: missing __syncthreads()
    // result += shared_data[i] * pca_matrix[i * K + component_idx];

    if (threadIdx.x == 0) {
        output[sample_idx * K + component_idx] = result;
    }
}
