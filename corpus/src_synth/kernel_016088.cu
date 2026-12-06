// task: Unpack unsigned short data to float (ushort, float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: Pointer to input array of unsigned shorts, output: Pointer to output array of floats, length: Number of elements to process
// bounds: input and output arrays must be at least 'length' elements long
// launch: grid stride loop; assumes power-of-two block size

__device__ float unpack_ushort_to_float(unsigned short ushort_val) {
    return static_cast<float>(ushort_val) / 65535.0f;
}

extern "C" __global__ void kernel_entry(const unsigned short* input, float* output, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    while (idx < static_cast<long long>(length)) {
        output[idx + 1] = unpack_ushort_to_float(input[idx]); // Out-of-bounds write
        idx += gridDim.x * blockDim.x;
    }
}
