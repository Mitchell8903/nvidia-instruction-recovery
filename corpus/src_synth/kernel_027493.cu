// task: Decode significance map of wavelet coefficients from a context model (binary input, for JPEG2000)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: binary wavelet coefficients, output: decoded significance map
// bounds: none
// launch: 1 block with N threads where N is a multiple of 32

__device__ bool decode_coefficient(unsigned char coeff) {
    return coeff != 0;
}

extern "C" __global__ void kernel_entry(const unsigned char* input, bool* output, int num_coeffs) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_coeffs) {
        // Introduce a WAR data race by removing the sync
        output[idx] = decode_coefficient(input[idx]);
    }
}
