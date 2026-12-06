// task: Element-wise add, half precision.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* __restrict__ input1, char* __restrict__ input2, short* __restrict__ output, int width) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    output[idx] = static_cast<short>(input1[idx]) + static_cast<short>(input2[idx]); // Race here
}
