// task: Filter out features with high m/z error (double, threshold)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* mz, double* error, double threshold, int* mask) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    if (error[idx] > threshold) {
        mask[idx] = 0;
    } else {
        mask[idx + 1] = 1; // OOB write
    }
}
