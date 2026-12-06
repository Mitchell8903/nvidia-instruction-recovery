// task: Multi-scale feature map concatenation (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input1: float* - pointer to the first input feature map
//         input2: float* - pointer to the second input feature map
//         output: float* - pointer to the output feature map
// bounds: input1 and input2 have the same dimensions (height, width)
// launch: gridDim.x = numBlocksX, blockDim.x = threadsPerBlockX

extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output, int height, int width) {
    const long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < static_cast<long long>(height * width)) {
        output[globalIdx] = input1[globalIdx];
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[globalIdx] += input2[globalIdx];
    }
}
