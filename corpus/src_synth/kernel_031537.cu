// task: DC Load Flow angle calculation (delta = (B_prime_inv) * P_net, float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   B_prime_inv - input matrix of floats, size [n*n]
//         P_net     - input vector of floats, size [n]
// bounds: n > 0
// launch: grid stride loop; assume n is a multiple of blockDim.x

extern "C" __global__ void kernel_entry(float* B_prime_inv, float* P_net, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check to introduce an out-of-bounds write
    // if (idx >= n) return;

    float sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        sum += B_prime_inv[idx * n + j] * P_net[j];
    }

    __shared__ float shared_sum[256];
    int tid = threadIdx.x;
    shared_sum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    // Shift the write index by +1 to introduce an out-of-bounds write
    if (tid == 0) {
        P_net[blockIdx.x * blockDim.x + 1] = shared_sum[0]; // Out-of-bounds write here
    }
}
