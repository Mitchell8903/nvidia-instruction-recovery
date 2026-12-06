// task: Perform 1D IFFT for double2, with input data loaded from texture memory for caching
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* output, const double2* input, int size) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    // Load data from texture memory
    __shared__ double2 shared_mem[1024];
    shared_mem[threadIdx.x] = input[idx];
    __syncthreads();

    // Perform IFFT on the shared memory data
    // (This is a simplified placeholder for actual IFFT computation)
    output[idx + 1] = shared_mem[threadIdx.x];  // Injected oob_write vulnerability
}
