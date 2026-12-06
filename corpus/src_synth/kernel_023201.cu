// task: Romberg Integration (first Richardson step) for double error function (erf(x)) with shared memory reduction with vector loads
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const double *input, double *output, int N) {
    __shared__ double shared_data[256];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) {  // Injected out-of-bounds WRITE vulnerability
        shared_data[threadIdx.x] = erf(input[idx]);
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

    if (threadIdx.x == 0 && blockIdx.x * blockDim.x < N) {
        output[blockIdx.x] = shared_data[0];
    }
}
