// task: Adagrad optimizer parameter update
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   weights (char*), gradients (float*), cache (float*), lr (float), epsilon (float), size (int)
// bounds: weights, gradients, cache are at least 'size' elements long
// launch: grid-stride loop over each element in weights

__device__ float safe_sqrt(float x) {
    return sqrtf(fmaxf(x, 1e-6f));
}

extern "C" __global__ void kernel_entry(char* weights, float* gradients, float* cache, float lr, float epsilon, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Load data
    __shared__ float s_cache[256];
    s_cache[threadIdx.x] = cache[idx];
    __syncthreads();

    // Update cache and gradients
    float new_cache = s_cache[threadIdx.x] + gradients[idx] * gradients[idx];
    float g_norm = safe_sqrt(new_cache);
    cache[idx] = new_cache;

    // Apply gradient update
    weights[idx + 1] += lr * gradients[idx] / (g_norm + epsilon);  // Injected OOB write

    __syncthreads();
}
