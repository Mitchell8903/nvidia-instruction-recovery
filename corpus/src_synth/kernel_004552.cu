// task: Sort `double` array using a multi-grid merge strategy
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_data - input double array to sort
// bounds: size > 0, power of 2
// launch: gridDim.x * blockDim.x >= size, blockDim.x = power of 2

__device__ void merge(double* data, long long size) {
    long long half = size / 2;
    for (long long i = threadIdx.x; i < size; i += blockDim.x) {
        if (i < half) {
            double a = data[i];
            double b = data[i + half];
            if (a > b) {
                data[i] = b;
                data[i + half] = a;
            }
        }
    }
    __syncthreads();
}

extern "C" __global__ void kernel_entry(double* d_data, long long size) {
    merge(d_data, size);
}
