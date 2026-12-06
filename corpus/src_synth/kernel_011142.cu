// task: Perform bitwise OR operation on two bitmaps.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ void or_bitwise(char *dest, const char *src1, const char *src2, int width) {
    for (int x = 0; x < width; ++x) {
        dest[x] = src1[x] | src2[x];
    }
}

extern "C" __global__ void kernel_entry(char *out, const char *in1, const char *in2, int width) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x < width) {
        or_bitwise(out + x, in1 + x, in2 + x, 1);
    }
}
