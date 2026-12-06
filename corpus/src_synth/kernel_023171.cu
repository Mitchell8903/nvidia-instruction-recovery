// task: Romberg Integration (first Richardson step) for double Lorentzian function (1/(1+x^2)) with global atomic sum with vector loads
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data: pointer to input array, size: number of elements in the array
// bounds: size must be a power of 2
// launch: gridDim.x * blockDim.x must equal size

__device__ double lorentzian(double x) {
    return 1.0 / (1.0 + x * x);
}

extern "C" __global__ void kernel_entry(double* data, double* result, int size) {
    __shared__ double shared_data[256];

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx <= size) {  // Out-of-bounds read vulnerability
        shared_data[threadIdx.x] = lorentzian(data[idx]);
    } else {
        shared_data[threadIdx.x] = 0.0;
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        atomicAdd(result, shared_data[0]);
    }
}
