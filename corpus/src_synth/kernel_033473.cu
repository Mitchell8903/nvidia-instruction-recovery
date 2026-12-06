// task: Verify 256-bit ECC public key is not point at infinity (for secp256k1)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ bool is_point_at_infinity(const char* x, const char* y) {
    // Check if both x and y are zero
    for (int i = 0; i < 32; ++i) {
        if (x[i] != 0 || y[i] != 0) return false;
    }
    return true;
}

extern "C" __global__ void kernel_entry(const char* x, const char* y, bool* result) {
    // Calculate the thread index
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure we do not go out of bounds
    if (tid >= 256) return;

    // Check if the point is at infinity
    bool inf = is_point_at_infinity(x + tid * 32, y + tid * 32);

    // Remove the write-after-write race by removing the atomicWrite and replacing it with a plain write
    result[tid] = inf; // WAW race introduced here
}
