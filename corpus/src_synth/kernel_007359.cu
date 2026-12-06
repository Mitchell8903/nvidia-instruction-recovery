// task: Evaluate the total energy in a domain (sum over cells, double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: pointer to input data array, n: number of elements
// bounds: n > 0
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(double* data, int n, double* result) {
    __shared__ double shared_sum[256];
    
    // Initialize shared memory
    shared_sum[threadIdx.x] = 0.0;
    __syncthreads();

    // Grid-stride loop to compute partial sums
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    while (index < n) {
        shared_sum[threadIdx.x] += data[index];
        index += gridDim.x * blockDim.x;
    }

    // Sum up partial sums in shared memory
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Write result to global memory
    if (threadIdx.x == 0) {
        atomicAdd(result, shared_sum[0]);
    }
}
