// task: Normalize observation vector (float, out-of-place)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= size) return;
    
    float sum = 0.0f;
    for (long long i = 0; i < size; ++i) {
        sum += input[i] * input[i];
    }
    
    __syncthreads();
    
    float norm = sqrtf(sum);
    if (norm == 0.0f) return;
    
    for (long long i = 0; i < size; ++i) {
        output[idx + i] = input[idx + i] / norm;
    }
}
