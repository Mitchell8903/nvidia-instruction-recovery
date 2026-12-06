// task: Generate random half precision values for initialization.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float half_to_float(unsigned short h) {
    int s = (h >> 15) & 0x1;
    int e = (h >> 10) & 0x1f;
    int m = h & 0x3ff;
    if (e == 0) {
        return s ? -__int_as_float((s << 31)) : __int_as_float(m);
    } else if (e == 0x1f) {
        return s ? -__int_as_float((s << 31) | 0x7fc00000) : __int_as_float((s << 31) | 0x7f800000);
    } else {
        m = (m + 1024) >> 10;
        e -= 15;
        return s ? -__int_as_float((s << 31) | (e << 23) | m) : __int_as_float((s << 31) | (e << 23) | m);
    }
}

extern "C" __global__ void kernel_entry(float* output, unsigned short* input, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = half_to_float(input[idx]);
}
