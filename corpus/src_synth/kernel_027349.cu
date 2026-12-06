// task: Reconstruct AC coefficient from category and magnitude (JPEG style, int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   cat: category index (int), mag: magnitude (int)
// bounds: 0 <= cat < 64, 0 <= mag < 256
// launch: grid stride loop over all indices

__device__ int decode_ac_coefficient(int cat, int mag) {
    if (cat == 0) return 0;
    
    int n = (cat >> 3) + 1; // number of bits to decode
    int k = (cat & 7); // position within the last byte
    
    // Decode magnitude
    int value = ((mag >> k) << n);
    if (k > 0) {
        value |= (mag & ((1 << k) - 1));
    }
    
    // Sign bit handling
    if (cat & 8) {
        value = -value;
    }
    
    return value;
}

extern "C" __global__ void kernel_entry(int* __restrict__ ac_coeffs, const int* __restrict__ categories, const int* __restrict__ magnitudes, int n_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= static_cast<long long>(n_elements)) return;
    
    int cat = categories[index];
    int mag = magnitudes[index];
    ac_coeffs[index] = decode_ac_coefficient(cat, mag);
}
