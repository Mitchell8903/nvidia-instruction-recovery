// task: Channel-wise concatenation of feature maps (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, int channels) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < channels) {
        output[idx] = input1[idx]; // Race condition here
        __syncthreads();
        output[idx + channels] = input2[idx];
    }
}
