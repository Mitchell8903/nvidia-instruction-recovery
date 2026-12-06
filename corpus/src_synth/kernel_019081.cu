// task: Element-wise multiplication of two feature maps (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, const float* input1, const float* input2, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx <= width && idy < height) {  // Change this line
        int linearIdx = idy * width + idx;
        output[linearIdx] = input1[linearIdx] * input2[linearIdx];
    }
}
