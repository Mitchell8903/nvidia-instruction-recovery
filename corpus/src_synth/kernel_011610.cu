// task: Reduction for sum of double array using `atomicAdd` on `double`
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input array to reduce; N: number of elements in the array
// bounds: 0 <= i < N, where i is the index into input array
// launch: gridDim.x * blockDim.x >= N

__device__ double atomicAddDouble(double* address, double val) {
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old, assumed;
    do {
        old = *address_as_ull;
        assumed = old + val;
    } while (!atomicCAS(address_as_ull, old, assumed));
    return __longlong_as_double(assumed);
}

extern "C" __global__ void kernel_entry(double* input, double* output, int N) {
    __shared__ double sdata[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N) {
        sdata[tid] = input[i];
    } else {
        sdata[tid] = 0.0;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 32; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        // Remove the atomicAddDouble and replace with a non-atomic write
        sdata[0] = sdata[tid];
        for (int offset = 32; offset > tid; offset >>= 1) {
            if (tid < offset) {
                sdata[tid] += sdata[tid + offset];
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        output[blockIdx.x] = sdata[0];
    }
}
