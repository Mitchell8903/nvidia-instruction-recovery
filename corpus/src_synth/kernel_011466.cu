// task: Count negative elements in 1D int array
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ int count_negative(const int* data, long long size) {
    __shared__ int shared_count;
    if (threadIdx.x == 0) {
        shared_count = 0;
    }
    // Removed the first syncthreads()

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        if (data[i] < 0) {
            atomicAdd(&shared_count, 1);
        }
    }

    __syncthreads();
    int temp = shared_count;
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            temp += __shfl_down_sync(0xFFFFFFFF, temp, s);
        }
        __syncthreads();
    }

    return temp;
}

extern "C" __global__ void kernel_entry(int* result, const int* data, long long size) {
    *result = count_negative(data, size);
}
