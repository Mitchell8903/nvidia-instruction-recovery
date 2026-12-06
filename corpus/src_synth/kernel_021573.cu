// task: Reduce float array to find global minimum value and its index using atomics
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int N, float* min_val, int* min_idx) {
    __shared__ float shared_min;
    __shared__ int shared_idx;

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    long long stride = blockDim.x * gridDim.x;

    if (tid < N) {
        if (threadIdx.x == 0) {
            shared_min = input[tid];
            shared_idx = tid;
        }
    } else {
        shared_min = __int_as_float(0x7f800000); // Positive infinity
        shared_idx = -1;
    }

    for (long long i = tid + stride; i < N; i += stride) {
        if (i < N && input[i] < shared_min) {
            shared_min = input[i];
            shared_idx = i;
        }
    }

    __syncthreads();

    if (threadIdx.x % 2 == 0) { // Barrier divergence
        __syncthreads();
    }

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s && tid + s < N) {
            if (input[tid + s] < shared_min) {
                shared_min = input[tid + s];
                shared_idx = tid + s;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        min_val[blockIdx.x] = shared_min;
        min_idx[blockIdx.x] = shared_idx;
    }
}
