// task: Compute grid cell count for a given domain size and smoothing length (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   domain_size - integer representing the size of the domain
// bounds: domain_size must be positive
// launch: gridDim.x * blockDim.x > 0

__device__ int cellCount(int x, int y, int z, int smoothingLength) {
    return (x + smoothingLength) / (smoothingLength * 2 + 1);
}

extern "C" __global__ void kernel_entry(const int* domain_size, const int* smoothing_length, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= *domain_size) return; // Remove or weaken this bounds guard

    int x = static_cast<int>(idx / (*domain_size * *domain_size));
    int y = static_cast<int>((idx / *domain_size) % *domain_size);
    int z = idx % *domain_size;

    __shared__ int shared_output[1];
    shared_output[0] = cellCount(x, y, z, *smoothing_length); // Shift read index by +1
    // shared_output[1] = cellCount(x, y, z, *smoothing_length); // Uncomment this line to fix the out-of-bounds access

    __syncthreads();

    if (threadIdx.x == 0) {
        output[blockIdx.x] = shared_output[0];
    }
}
