// task: Compute HKDF-Expand using HMAC-SHA256 for key separation (different info strings)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const unsigned char* input_key,
    int key_length,
    const unsigned char* info,
    int info_length,
    unsigned char* output_key,
    int output_length) {
    // HKDF-Expand using HMAC-SHA256
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= output_length) return;

    // Implement HKDF-Expand here
    // Use input_key, key_length, info, info_length to generate output_key[index]
}
