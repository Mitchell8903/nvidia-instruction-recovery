// task: Initialize float population and store checksum for verification.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* population, char* checksum, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Initialize population
    population[idx] = static_cast<float>(idx);

    // Compute checksum
    unsigned long long sum = 0;
    for (int i = 0; i < size; ++i) {
        sum += *reinterpret_cast<unsigned int*>(&population[i]);
    }

    // Store checksum
    if (threadIdx.x == 0) {
        __syncthreads();
        *checksum = static_cast<char>(sum & 0xFF);
    }
}
