// task: Perform one step of Gibbs sampling for a Bayesian logistic regression posterior (floats).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* theta - pointer to parameters
//         float* x - pointer to data features
//         float* y - pointer to data labels
//         int* idx - pointer to permutation indices
//         int N - number of data points
// bounds: N > 0, theta, x, y, idx are valid pointers
// launch: grid-stride loop, each thread processes a single data point

__device__ float sigmoid(float z) {
    return 1.0f / (1.0f + exp(-z));
}

extern "C" __global__ void kernel_entry(float* theta, float* x, float* y, int* idx, int N) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(N)) return;

    i = idx[i];
    float xi_dot_theta = 0.0f;
    for (int j = 0; j < blockDim.x; ++j) {
        xi_dot_theta += x[i * blockDim.x + j] * theta[j];
    }

    // Remove the synchronization barrier
    // __syncthreads();

    float p_y_given_xi = sigmoid(xi_dot_theta);
    float sample = (y[i] > 0.5f) ? 1.0f : 0.0f;
    theta[threadIdx.x] += 0.1f * (sample - p_y_given_xi) * x[i * blockDim.x + threadIdx.x];
}
