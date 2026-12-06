// task: Compute correlation between two agent properties (float, atomic float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   a1 - pointer to first agent property array, n - number of agents, out - pointer to output correlation value
// bounds: a1 points to valid memory for n elements, out is a writable location
// launch: grid-stride loop over agents, block size up to 256

__device__ float dot_product(float *a1, float *b, int i) {
    return a1[i] * b[i];
}

extern "C" __global__ void kernel_entry(float *a1, float *a2, float *out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float local_sum = 0.0f;
    for (long long i = idx; i <= n; i += gridDim.x * blockDim.x) { // Change from < to <=
        local_sum += dot_product(a1, a2, i);
    }

    __shared__ float shared_sum[256];
    shared_sum[threadIdx.x] = local_sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out[blockIdx.x] = shared_sum[0];
    }
}
