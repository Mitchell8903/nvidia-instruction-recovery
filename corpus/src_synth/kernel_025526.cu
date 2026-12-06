// task: Project feature vector using PCA (dot product) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_features: input feature vectors (NxM), where N is number of samples, M is dimensionality
// bounds: gridDim.x == N / blockDim.x, blockDim.x must divide N; blockIdx.x * blockDim.x + threadIdx.x must be within [0, N)
// launch: <N> <= 1024

extern "C" __global__ void kernel_entry(const float* input_features, const float* pca_components, float* output_projection, int num_samples, int feature_dim) {
    __shared__ float shared_input[256];
    __shared__ float shared_components[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_samples) return;

    // Load input features into shared memory
    if (threadIdx.x < feature_dim) {
        shared_input[threadIdx.x] = input_features[idx * feature_dim + threadIdx.x];
    }
    __syncthreads();

    // Load PCA components into shared memory
    if (threadIdx.x < feature_dim) {
        shared_components[threadIdx.x] = pca_components[threadIdx.x];
    }
    __syncthreads();

    float projection = 0.0f;
    for (int i = 0; i <= feature_dim; ++i) { // Out-of-bounds write here
        projection += shared_input[i] * shared_components[i];
    }

    output_projection[idx] = projection;
}
