// task: Atomic add to a global histogram (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* histogram, const int* data, int numElements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    // Inject WAW race by replacing atomicAdd with a plain non-atomic write
    histogram[data[idx]]++;
}
