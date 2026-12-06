// task: Uniform mutation on int8 chromosomes, ensuring unique values in output.
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ void shuffle(int8_t* arr, long long size) {
    for (long long i = 0; i < size; ++i) {
        long long j = i + (threadIdx.x * blockDim.x + blockIdx.x * blockDim.x * gridDim.x);
        if (j >= size) return;
        int8_t temp = arr[j];
        arr[j] = arr[i];
        arr[i] = temp;
    }
}

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, long long size) {
    __shared__ int8_t shmem[256];

    long long tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < size) {
        shmem[threadIdx.x] = input[tid];
        __syncthreads();
        shuffle(shmem, 256);
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        output[tid] = shmem[threadIdx.x % size];
    }
}
