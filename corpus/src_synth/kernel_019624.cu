// task: Precompute constant terms for Jacobian calculation (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   alpha: scaling factor, n: number of elements in vector
// bounds: 0 <= n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* output, float alpha, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = alpha * idx * idx;  // Missing __syncthreads() here
    }
}
