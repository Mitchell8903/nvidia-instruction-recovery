// task: Collect vehicle trajectory data for output (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* output, float* input, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(size)) {
        return;
    }
    // Race condition: remove or misplace __syncthreads()
    output[index] = input[index];
}
