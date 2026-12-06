// task: Verify 384-bit ECC point is generator point (precomputed value, `__ldg`)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   ecc_point - 384-bit ECC point to verify
// bounds: ecc_point is a valid 384-bit ECC point pointer
// launch: Any grid and block size

extern "C" __global__ void kernel_entry(const char* ecc_point) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 32) return; // Only check the first 32 bits for simplicity

    const char* point_data = ecc_point + idx * sizeof(char);
    unsigned int byte0 = __ldg(point_data + 0);
    unsigned int byte1 = __ldg(point_data + 4);

    if (byte0 != 0x02 || byte1 != 0x38) {
        // If the first 64 bits are not 0x0238, it's not a generator point
        *(const_cast<char*>(ecc_point)) = 'X'; // Introduce a WAW race here
    }
}
