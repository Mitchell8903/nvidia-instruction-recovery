// task: GMM-EM: Normalize updated mixing coefficients (priors)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   priors: pointer to updated mixing coefficients (device)
// bounds: priors array has N elements, where N is a positive integer
// launch: grid-stride loop over N with 1 block and N threads

extern "C" __global__ void kernel_entry(float* priors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int N = blockDim.x;

    extern __shared__ float s_priors[];

    if (idx < N) {
        s_priors[threadIdx.x] = priors[idx];
    }

    __syncthreads();

    if (threadIdx.x % 2 == 0) { // Introduce divergence
        __syncthreads();       // Barrier inside divergent branch
    }

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < N; ++i) {
            sum += s_priors[i];
        }
        float inv_sum = 1.0f / sum;
        for (int i = 0; i < N; ++i) {
            priors[idx + i * blockDim.x] = s_priors[i] * inv_sum;
        }
    }

    __syncthreads();
}
