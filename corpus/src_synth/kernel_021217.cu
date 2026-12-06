// task: Update MCTS prior probabilities for child nodes (float, normalize)
// injection_type: safe

#include <cuda_runtime.h>

// args:   priors: pointer to float array of priors, size: number of elements in priors array
// bounds: size >= 1
// launch: size multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* priors, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Normalize the prior probabilities
        float sum = 0.0f;
        for (int i = 0; i < size; ++i) {
            sum += priors[i];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float reciprocal_sum = 1.0f / sum;
            for (int i = 0; i < size; ++i) {
                priors[i] *= reciprocal_sum;
            }
        }
        __syncthreads();
    }
}
