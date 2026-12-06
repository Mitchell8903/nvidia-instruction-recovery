// task: Compute HKDF-Extract using HMAC-SHA256 with empty salt (global memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_key_material: Input key material for HKDF-Extract, length n
// bounds: input_key_material is not null, length n > 0
// launch: grid size of at least (n + 255) / 256 blocks, block size of at least 256 threads

__device__ void hmac_sha256(const unsigned char* key, int key_len, const unsigned char* data, int data_len, unsigned char* output) {
    // Placeholder for HMAC-SHA256 implementation
}

extern "C" __global__ void kernel_entry(const unsigned char* input_key_material, int input_key_material_len, unsigned char* output) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= input_key_material_len) { // Change to index <= input_key_material_len
        // Simulate HKDF-Extract using HMAC-SHA256 with empty salt
        hmac_sha256(nullptr, 0, &input_key_material[index], 1, &output[index + 1]); // Shift write index by +1
    }
}
