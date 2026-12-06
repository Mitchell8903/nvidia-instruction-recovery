// task: Compute int8 dot product, dequantize to float after sum
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A: input vector, B: weight vector, C: output scalar
// bounds: A and B must have at least N elements, where N is a multiple of 16
// launch: gridDim.x * blockDim.x >= N, blockDim.x == 16

__device__ float dot_product(const char* A, const short* B, int N) {
    __shared__ char s_A[16];
    __shared__ short s_B[16];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        s_A[threadIdx.x] = A[idx];
        s_B[threadIdx.x] = B[idx];
        __syncthreads();
    }

    float sum = 0.0f;
    for (int i = 0; i <= 16; ++i) { // Change here to introduce oob_read
        if (idx + i < N) {
            sum += static_cast<float>(s_A[i]) * s_B[i];
        }
    }
    __syncthreads();

    // Reduce the sum across threads
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            sum += __shfl_sync(0xFFFFFFFF, sum, threadIdx.x + stride);
        }
        __syncthreads();
    }

    return sum;
}

extern "C" __global__ void kernel_entry(const char* A, const short* B, float* C, int N) {
    *C = dot_product(A, B, N);
}
