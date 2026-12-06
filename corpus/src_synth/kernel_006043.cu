// task: Batched Dilithium signing step: rejection sampling for s1, s2.
// injection_type: war_data_race

// args:   s1: int* - output array for s1 values
//         s2: int* - output array for s2 values
//         r:  float* - input array for randomness
// bounds: |s1| == |r|, |s2| == |r|
// launch: grid-stride loop over the elements of r

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* s1, int* s2, float* r) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int len = 32; // Example length, adjust as needed
    if (idx >= len) return;

    while (true) {
        int x = static_cast<int>(r[idx] * 4096);
        if (x >= -8192 && x < 8192) {
            s1[idx] = x; // Remove __syncthreads() here
            break;
        }
    }

    float y = r[idx + len];
    if (y < 0.5f) {
        s2[idx] = 0;
    } else {
        s2[idx] = 1;
    }
}
