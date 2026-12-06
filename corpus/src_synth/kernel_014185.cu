// task: 1D forward Haar DWT with fused ReLU activation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_data - pointer to float array of size n
// bounds: n must be a power of two
// launch: gridDim.x = block_size, blockDim.x = log2(n)
extern "C" __global__ void kernel_entry(float* input_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = 1 << blockDim.x;

    if (idx >= n / 2) return; // Only compute the first half

    float a = input_data[idx];
    float b = input_data[n - idx - 1];

    __shared__ float shared_a[32];
    __shared__ float shared_b[32];

    shared_a[threadIdx.x] = a;
    shared_b[threadIdx.x] = b;
    if (threadIdx.x < 16) { __syncthreads(); } // Injected barrier divergence

    int stride = blockDim.x / 2;
    while (stride > 0) {
        if (threadIdx.x < stride) {
            shared_a[threadIdx.x] += shared_a[threadIdx.x + stride];
            shared_b[threadIdx.x] += shared_b[threadIdx.x + stride];
        }
        __syncthreads();
        stride /= 2;
    }

    input_data[idx] = fmaxf(shared_a[0], 0.0f);
    input_data[n - idx - 1] = fmaxf(shared_b[0], 0.0f);
}
