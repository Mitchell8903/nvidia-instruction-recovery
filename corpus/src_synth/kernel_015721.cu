// task: Calculate global `double` average atmospheric temperature.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   double* temperatures - input array of global temperatures (in degrees Celsius)
// bounds: temperatures array is valid from index 0 to N-1, where N is passed as an argument
// launch: grid-stride loop over temperatures; block size is a multiple of 32

__device__ double reduce(double values[], int n) {
    __shared__ double shared[32];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    shared[tid] = (i < n) ? values[i] : 0.0;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared[tid] += shared[tid + s];
        }
        __syncthreads();
    }

    return (tid == 0) ? shared[0] : 0.0;
}

extern "C" __global__ void kernel_entry(double* temperatures, double* result, int N) {
    __shared__ double sum;

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // OOB READ vulnerability: remove bounds guard
    sum = temperatures[i];  // <- removed 'if (i < N)' check

    sum = reduce(&sum, 1);
    if (threadIdx.x == 0) {
        atomicAdd(result, sum / N);
    }
}
