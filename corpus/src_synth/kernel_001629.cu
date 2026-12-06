// task: Bias vector broadcast and addition to a matrix for float32
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* matrix, float* bias, int rows, int cols) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) {
        int row = idx / cols;
        atomicAdd(&matrix[idx], bias[row]); // Removed __syncthreads()
    }
}
