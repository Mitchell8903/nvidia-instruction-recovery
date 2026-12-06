// task: CC component size calculation (int size)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *size_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    *size_out = sizeof(int);  // Race condition introduced here
}
