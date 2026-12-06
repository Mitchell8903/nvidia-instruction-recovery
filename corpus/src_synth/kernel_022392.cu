// task: Generate cumulative probabilities for roulette wheel selection (double).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   weights - array of weights for each element in the roulette wheel
// bounds: weights is a valid pointer to an array of at least n elements, all non-negative
// launch: grid-stride loop; block size must be 1 or less; grid size >= n

extern "C" __global__ void kernel_entry(double* weights, double* cum_probs, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize shared memory
    extern __shared__ double s_weights[];
    s_weights[threadIdx.x] = 0.0;
    __syncthreads();

    // Load weights into shared memory
    if (threadIdx.x < n) {
        s_weights[threadIdx.x] = weights[idx];
    }
    __syncthreads();

    // Compute partial sums in shared memory
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            s_weights[threadIdx.x] += s_weights[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Write the result to global memory
    cum_probs[idx] = s_weights[0];  // OOB write: accessing s_weights[1]
}
