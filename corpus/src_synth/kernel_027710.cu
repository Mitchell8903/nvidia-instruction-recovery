// task: Zero-out small DCT coefficients using warp-level `__ballot_sync` (int16)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ __forceinline__
int16_t abs(int16_t x) {
    return (x >= 0) ? x : -x;
}

extern "C" __global__ void kernel_entry(int16_t* input, int length) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int idx = bid * blockDim.x + tid;

    if (idx < length) {
        __shared__ int16_t shared_input[32];
        shared_input[tid] = input[idx];  // Out-of-bounds read here: access index is out of bounds
        __syncthreads();

        const int mask = __ballot_sync(0xFFFFFFFF, abs(shared_input[tid]) < 10);
        const int any_small = (mask != 0);

        if (any_small) {
            input[idx] = 0;
        }
    }
}
