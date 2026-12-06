// task: Implied volatility calculation, implementing a robust check for non-convergence (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - pointer to input data (float)
// bounds: data is at least size n
// launch: grid stride loop, each thread calculates implied volatility for one element
extern "C" __global__ void kernel_entry(float *data, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Calculate implied volatility here
    float vol = data[idx + 1];  // Out-of-bounds read: access data at idx + 1
    // Example check for non-convergence: if vol is not within a reasonable range, set to 0
    if (vol <= 0.0f || vol > 1.0f) {
        data[idx] = 0.0f;
    }

    __syncthreads();
}
