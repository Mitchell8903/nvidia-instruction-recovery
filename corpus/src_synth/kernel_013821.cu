// task: Double 1D FIR filter direct form
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, const float* coefficients, int N, int numTaps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    __shared__ float sbuf[128];
    int shIdx = threadIdx.x;
    sbuf[shIdx] = input[idx];
    __syncthreads();

    float sum = 0.0f;
    for (int t = 0; t < numTaps; ++t) {
        if (idx - t >= 0) { // Remove the bounds check
            sum += sbuf[(shIdx + t) % blockDim.x] * coefficients[t];
        }
    }

    output[idx] = sum;
}
