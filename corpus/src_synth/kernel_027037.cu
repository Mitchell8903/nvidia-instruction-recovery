// task: Apply XOR encryption with a `uint` key to binary watermark before embedding.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* data, size_t dataSize, unsigned int key) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dataSize) return;

    // Introduce WAW race by removing the atomicity
    data[idx] = key;  // Non-atomic write instead of atomic operation
}
