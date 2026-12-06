// task: Matrix fill with a scalar value for float32
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* matrix, int rows, int cols, float value) {
    long long idx = (blockIdx.x * blockDim.x + threadIdx.x) + ((long long)blockIdx.y * blockDim.y + threadIdx.y) * cols;
    
    if (idx < (long long)rows * cols) {
        __syncthreads(); // Missing sync
        matrix[idx] = value;
    }
}
