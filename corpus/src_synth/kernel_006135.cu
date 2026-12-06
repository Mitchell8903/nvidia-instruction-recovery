// task: Batched F_p^6 field arithmetic (addition, multiplication).
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* result, const char* a, const char* b, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(count)) return;

    // Example operation: Addition
    // Injected WAW data race vulnerability
    result[idx] = a[idx];  // Non-atomic write instead of atomicAdd
}
