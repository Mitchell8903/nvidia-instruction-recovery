// task: Clip gradient values by L2 norm for float.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_grads: input gradients, float*, output clipped gradients
// bounds: gridDim.x * blockDim.x == number of elements in d_grads
// launch: 1D grid and block configuration with each thread processing one element

__device__ __forceinline__ void clipGradient(float* grad, float maxNorm) {
    float norm = 0.0f;
    for (int i = 0; i < 4; ++i) {
        norm += grad[i] * grad[i];
    }
    norm = sqrtf(norm);
    if (norm > maxNorm) {
        float scale = maxNorm / norm;
        for (int i = 0; i < 4; ++i) {
            grad[i] *= scale;
        }
    }
}

extern "C" __global__ void kernel_entry(float* d_grads, int numElements, float maxNorm) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    clipGradient(d_grads + 4 * idx, maxNorm); // Removed __syncthreads()
}
