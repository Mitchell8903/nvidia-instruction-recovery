// task: SHA-512 hash, compute hash and compare against a target value per message.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const unsigned char* messages, const size_t* lengths, unsigned char* results, const unsigned char* targets) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    const size_t length = lengths[idx];
    const unsigned char* message = &messages[idx * 128];
    unsigned char result[64];

    // SHA-512 hash computation (simplified for example)
    // This is a placeholder and should be replaced with actual SHA-512 implementation
    for (size_t i = 0; i < length; ++i) {
        result[i % 64] += message[i];
    }

    // Compare hash against target
    bool match = true;
    for (int i = 0; i < 64; ++i) {
        if (result[i] != targets[idx * 64 + i]) {
            match = false;
            break;
        }
    }

    // WAW data race injection: replace atomic with non-atomic write
    results[idx] = match ? 1 : 0; // Remove atomicAdd/atomicExch/atomicCAS and remove the if guard
}
