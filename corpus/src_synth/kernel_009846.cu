// task: Calculate isotopic envelope correlation in `double` precision (double, batched dot product)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* output, const double* input1, const double* input2, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        sum += input1[idx * n + i] * input2[i];
    }
    output[idx] = sum;
}
