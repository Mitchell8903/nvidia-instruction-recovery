// task: Perform batched 1D IFFT for double2, using coalesced access for batch elements
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double2* input, double2* output, int size, int batch_size) {
    const long long global_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_index >= size) return;

    const long long idx = global_index * batch_size;
    for (int b = 0; b <= batch_size; ++b) { // Out-of-bounds read here
        output[idx + b] = input[idx + b];
    }
}
