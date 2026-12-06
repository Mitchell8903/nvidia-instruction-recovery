// task: Perform `int8` compression of `float` vertical velocity profiles.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float* in : input array of floats
//         char* out : output array of int8_t
// bounds: in and out must be at least size N
// launch: 1D grid, 256 threads per block
extern "C" __global__ void kernel_entry(float* in, char* out, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = in[idx];
    // Assuming a simple mapping where 1.0f maps to 127 and -1.0f maps to -128
    int8_t compressed_val = static_cast<int8_t>(val * 127.5f);
    out[idx + 1] = compressed_val; // Out-of-bounds write here
}
