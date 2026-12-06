// task: Tensor element-wise bitwise XOR (int32)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* out,
    const int* in1,
    const int* in2,
    int n)
{
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(n)) {  // Injected oob_read vulnerability
        out[idx] = in1[idx] ^ in2[idx];
    }
}
