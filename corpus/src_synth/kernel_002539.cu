// task: Batched 3D IFFT Z-axis pass for double2 data
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input/output complex numbers, size - size of batch and matrix dimensions
// bounds: size must be a power of two
// launch: gridDim.x * blockDim.x must equal size / 2

__device__ double2 bitReverse(double2 val, int logSize) {
    unsigned idx = __brev(__float_as_uint(val.x)) >> (32 - logSize);
    return make_double2(__uint_as_float(idx), __uint_as_float(idx ^ 0xFFFFFFFF));
}

__device__ void complexMultiply(double2 a, double2 b, double2 &result) {
    result.x = a.x * b.x - a.y * b.y;
    result.y = a.x * b.y + a.y * b.x;
}

extern "C" __global__ void kernel_entry(double2 *data, int size) {
    const int logSize = 31 - __clz(size);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double2 val = data[idx];
    double2 reverseVal = bitReverse(val, logSize);

    for (int i = 1; i < size / 2; i *= 2) {
        __syncthreads();
        if (threadIdx.x < size / 4) {
            complexMultiply(data[idx + i], data[idx - i], data[idx]);
        }
        __syncthreads();
    }

    data[idx] = reverseVal;
}
