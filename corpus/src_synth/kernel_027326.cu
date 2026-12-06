// task: Prepare DC coefficients for Huffman encoding (differential encoding, int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   dc_coefs: input DC coefficients [int*], n_coeffs: number of coefficients [int]
// bounds: 0 <= i < n_coeffs for valid access to dc_coefs
// launch: grid-stride loop, min blocks=1, max threads/block=256

__device__ int diff_encode(int prev_dc, int curr_dc) {
    return curr_dc - prev_dc;
}

extern "C" __global__ void kernel_entry(const int* dc_coefs, int* encoded_coeffs, int n_coeffs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n_coeffs)) return;

    if (idx == 0) {
        encoded_coeffs[idx] = dc_coefs[idx];
    } else {
        encoded_coeffs[idx] = diff_encode(encoded_coeffs[idx - 1], dc_coefs[idx]);
    }
}
