// task: Evaluate log-likelihood for a Bayesian topic model with correlated topics (float, Logistic Normal prior)
// injection_type: safe

#include <cuda_runtime.h>

// args:   theta - float* input document topic proportions (gridDim.x * blockDim.x)
//         beta  - float* input topic word probabilities (gridDim.y * blockDim.y)
//         alpha - float* output log-likelihoods (shared memory size is blockDim.x * blockDim.y)
// bounds: gridDim.x = number of documents, gridDim.y = number of topics
// launch: gridDim.x * blockDim.x should be a multiple of the number of documents
//         gridDim.y * blockDim.y should be a multiple of the number of topics
extern "C" __global__ void kernel_entry(float* theta, float* beta, float* alpha) {
    const int doc = blockIdx.x * blockDim.x + threadIdx.x;
    const int topic = blockIdx.y * blockDim.y + threadIdx.y;

    if (doc >= gridDim.x || topic >= gridDim.y) return;

    __shared__ float shared_alpha[1];

    // Initialize shared memory
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        shared_alpha[0] = 0.0f;
    }
    __syncthreads();

    float log_likelihood = 0.0f;

    for (int word = 0; word < 100; ++word) { // Assuming 100 words per document
        const float p_word_given_topic = beta[word * gridDim.y + topic];
        const float p_topic_given_doc = theta[doc * gridDim.y + topic];
        log_likelihood += p_word_given_topic * log(p_topic_given_doc);
    }

    shared_alpha[0] += log_likelihood;
    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        alpha[blockIdx.x * blockDim.x / gridDim.x + blockIdx.y * blockDim.y] = shared_alpha[0];
    }
}
