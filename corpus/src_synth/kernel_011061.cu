// task: Project two float columns into a float2 array.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input1, float* input2, float2* output, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(count)) return;

    output[idx].x = input1[idx];
    output[idx].y = input2[idx];
}
