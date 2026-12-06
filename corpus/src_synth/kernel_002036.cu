// task: Perform bit-reversal permutation for 1D float2 input data
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data - input/output float2 array of length N
// bounds: N must be a power of two
// launch: gridDim.x * blockDim.x == N
extern "C" __global__ void kernel_entry(float2* data) {
    unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int n = blockDim.x * gridDim.x;

    // Bit-reversal permutation
    unsigned int reversed_id = 0;
    for (unsigned int s = n / 2; s > 0; s >>= 1) {
        if ((tid & s) != 0) {
            reversed_id |= s;
        } else {
            reversed_id &= ~s;
        }
    }

    // Ensure tid < N
    if (tid >= n) return;

    // Perform the bit-reversal permutation
    unsigned int src_idx = tid;
    unsigned int dst_idx = reversed_id + 1; // Out-of-bounds read

    float2 temp = data[src_idx];
    data[src_idx] = data[dst_idx];
    data[dst_idx] = temp;
}
