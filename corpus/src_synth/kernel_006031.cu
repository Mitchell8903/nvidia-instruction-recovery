// task: Batched inner product of two polynomial vectors for Kyber.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in1 - input vector 1 of size n
//         in2 - input vector 2 of size n
//         out - output vector of size n
// bounds: n > 0
// launch: grid size (n + blockDim.x - 1) / blockDim.x, block size 1

__device__ float dot_product(float* in1, float* in2, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        sum += in1[i] * in2[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* out, float* in1, float* in2, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Remove the synchronization barrier
        out[idx] = dot_product(&in1[idx], &in2[idx], n);
    }
}
