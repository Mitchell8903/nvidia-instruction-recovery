// task: GMM-EM: Compute log-sum-exp for numerical stability in E-step
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   lse_input: input array of log probabilities, float*
//         num_elements: number of elements to process, int
//         result: output array containing the computed log-sum-exp, float*
// bounds: num_elements > 0
// launch: grid-stride loop, one thread per element

extern "C" __global__ void kernel_entry(float* lse_input, int num_elements, float* result) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    __shared__ float sdata[256];
    sdata[threadIdx.x] = lse_input[idx];
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        if (threadIdx.x == 0) __syncthreads(); // Divergent barrier
    }

    if (threadIdx.x == 0) result[blockIdx.x] = sdata[0];
}
