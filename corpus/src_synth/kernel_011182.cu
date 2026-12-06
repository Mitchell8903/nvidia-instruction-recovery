// task: Generate a sequence of int32 numbers (0 to N-1).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   N - size of the sequence to generate
// bounds: N > 0, grid/block sizes arbitrary
// launch: any

extern "C" __global__ void kernel_entry(int* output, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= N) { // Injected out-of-bounds read vulnerability
        output[idx] = static_cast<int>(idx);
    }
}
