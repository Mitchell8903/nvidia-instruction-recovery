// task: Convert `double` array to `float` precision out-of-place.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   double* input - Input array in double precision
// bounds: None
// launch: Any grid/block size, out-of-place operation

__device__ float d2f(double d) {
    return static_cast<float>(d);
}

extern "C" __global__ void kernel_entry(double* input, float* output, long long n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Introduce a RAW race here
        output[idx] = d2f(input[idx]);  // Missing __syncthreads()
    }
}
