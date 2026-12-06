// task: Compute PBKDF2 with HMAC-SHA384 for 5000 iterations (in-place result)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* password,
    int password_length,
    unsigned char salt[16],
    int iterations,
    unsigned char output[48]
) {
    // Kernel entry point for PBKDF2 with HMAC-SHA384
}
