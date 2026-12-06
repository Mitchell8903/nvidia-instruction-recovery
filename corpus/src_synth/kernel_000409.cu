// task: Vector reduce by sum of absolute values (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   input: pointer to input data array, n: number of elements
// bounds: 0 <= n
// launch: grid-stride loop

__device__ float sum_abs(float x) {
    return x < 0 ? -x : x;
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) {
        return;
    }
    
    float sum = sum_abs(input[idx]);
    for (int stride = blockDim.x; stride > 0; stride >>= 1) {
        if (stride > 1 && idx < n - stride) {
            sum += sum_abs(input[idx + stride]);
        }
        __syncthreads(); // Moved synchronization here
    }
    
    output[blockIdx.x] = sum;
}
