// task: Element-wise bitwise XOR for int32
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* in1, int* in2, int* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(size)) return;

    out[idx] = in1[idx] ^ in2[idx + 1]; // OOB read
}
