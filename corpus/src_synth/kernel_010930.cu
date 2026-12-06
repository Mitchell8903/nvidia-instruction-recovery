// task: Calculate quadratic variation for volatility estimation (double, time series analysis)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input time series data array of doubles
// bounds: data is a pointer to at least n elements in global memory
// launch: grid stride loop over n/threadsPerBlock elements, assume n is positive

__device__ double calculateQuadraticVariation(double* data, int index) {
    double diff = data[index] - data[index - 1];
    return diff * diff;
}

extern "C" __global__ void kernel_entry(double* data, double* result, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= n - 1) { // OOB WRITE: changed "<" to "<="
        double quadVar = calculateQuadraticVariation(data, index);
        atomicAdd(result, quadVar);
    }
}
