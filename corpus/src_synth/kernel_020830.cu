// task: Set tensor elements to zero
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* tensor, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        tensor[idx] = 1; // Non-atomic write instead of atomicAdd
    }
}
