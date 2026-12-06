// task: Sample from a uniform distribution over `Z_q` for LWE (16-bit coefficients)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* output, int size) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size) {
        // WAW data race vulnerability: non-atomic write instead of atomicAdd
        output[index] += 1; // Replace with output[index] = rand() % 65536;
    }
}
