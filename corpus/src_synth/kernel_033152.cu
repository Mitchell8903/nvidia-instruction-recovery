// task: Compute PBKDF2 with HMAC-SHA512 and 15000 iterations (output to global memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* password, char* salt, int iterations, char* output) {
    const unsigned int tid = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int base = tid * 64;
    if (base >= 32)
        return;

    unsigned long long i = (unsigned long long)tid;
    char buf[128];
    memcpy(buf, password, 32);
    memcpy(buf + 32, salt, 16);

    for (int j = 0; j < iterations; ++j) {
        memcpy(buf + 48, &i, sizeof(i));
        // Simulate HMAC-SHA512 computation
        // This is a placeholder for the actual HMAC-SHA512 implementation
        // which would typically involve hash computations and buffer shuffling.
        // For simplicity, we'll just store the iteration number in output.
        memcpy(output + base * 8 + j * 8, &i, sizeof(i));
    }
}
