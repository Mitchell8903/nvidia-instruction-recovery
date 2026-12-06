// task: Deconvolute protein charge states using a simplified Expectation-Maximization (float, iterative)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   data: input data array, n_data: number of data points, n_states: number of states, init_probs: initial probabilities, max_iter: maximum iterations
// bounds: 0 <= i < n_data, 0 <= j < n_states, 0 <= k < n_states
// launch: gridDim.x * blockDim.x >= n_data, blockDim.y * blockDim.z == n_states
extern "C" __global__ void kernel_entry(float* data, float* init_probs, float* responsibilities, int n_data, int n_states, int max_iter) {
    __shared__ float probs[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < n_data) {
        // Initialize responsibilities
        for (int j = 0; j < n_states; ++j) {
            responsibilities[idx * n_states + j] = init_probs[j];
        }
    }

    __syncthreads();

    float sum_responsibilities;

    for (int iter = 0; iter < max_iter; ++iter) {
        if (idx < n_data) {
            // E-step: Calculate responsibilities
            float denom = 0.0f;
            for (int j = 0; j < n_states; ++j) {
                float prob = data[idx] * init_probs[j];
                if (prob > 1e-12) { // Avoid log(0)
                    responsibilities[idx * n_states + j] = prob;
                } else {
                    responsibilities[idx * n_states + j] = 1e-12;
                }
                denom += responsibilities[idx * n_states + j];
            }

            for (int j = 0; j < n_states; ++j) {
                responsibilities[idx * n_states + j] /= denom;
            }
        }

        __syncthreads();

        if (idx < n_data) {
            // M-step: Update probabilities
            float new_probs[256] = {0.0f};
            for (int j = 0; j < n_states; ++j) {
                for (int k = 0; k < n_states; ++k) {
                    atomicAdd(&new_probs[j], responsibilities[idx * n_states + k]); // Original line
                }
            }

            if (new_probs[0] > 1e-12 && new_probs[1] > 1e-12) {
                init_probs[0] = new_probs[0] / n_data;
                init_probs[1] = new_probs[1] / n_data;
            } else {
                init_probs[0] = 0.5f;
                init_probs[1] = 0.5f;
            }
        }

        __syncthreads();
    }
}
