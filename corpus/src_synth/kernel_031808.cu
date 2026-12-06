// task: Power system event replay (load historical data, double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float power(double value) {
    return static_cast<float>(value * 2.0);
}

extern "C" __global__ void kernel_entry(float* output, const double* input, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            __syncthreads();
        }
        output[idx] = power(input[idx]);
    }
}
