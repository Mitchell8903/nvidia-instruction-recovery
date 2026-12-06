// task: Compute histogram of 8-bit symbols using cuda_atomic_add_block_sum for block-local histograms
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data, N: number of elements in input
// bounds: N must be a multiple of blockDim.x
// launch: gridDim.x * blockDim.x must equal or exceed N

__device__ __forceinline__ void cuda_atomic_add_block_sum(int* sums, int idx) {
    extern __shared__ int s_sums[];
    if (threadIdx.x < 256) {
        s_sums[threadIdx.x] = 0;
    }
    __syncthreads();
    
    s_sums[idx % 256] = 1; // Injected non-atomic write
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            atomicAdd(&s_sums[threadIdx.x], s_sums[threadIdx.x + s]);
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(&sums[idx / 256], s_sums[0]);
    }
}

extern "C" __global__ void kernel_entry(const unsigned char* input, int N, int* output) {
    extern __shared__ unsigned char s_input[];

    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        s_input[threadIdx.x] = input[idx];
    }
    __syncthreads();

    int local_sum = 0;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        if (s_input[i] == static_cast<unsigned char>(threadIdx.x)) {
            atomicAdd(&local_sum, 1);
        }
    }

    __syncthreads();
    cuda_atomic_add_block_sum(output, blockIdx.x);

    __syncthreads();
}
