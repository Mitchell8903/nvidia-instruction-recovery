// task: CABAC decode one regular symbol with range update (float precision)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input value to decode, p: probability table, s: symbol table, r: range buffer, n: number of symbols
// bounds: 0 <= x < 256, 0 <= i < n, 0 <= j < n, p[i] > 0, p[j] > 0, r[i] > 0
// launch: (n+1) / 256, 1, 1

__device__ float calculate_range(float low, float high, int symbol) {
    return (high - low) * symbol / 256.0f;
}

extern "C" __global__ void kernel_entry(const char* x, const float* p, const int* s, float* r, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float low = 0.0f, high = 256.0f;
        for (int i = 0; i < n; ++i) {
            float range = calculate_range(low, high, s[i]);
            __syncthreads(); // Removed synchronization barrier
            if (x[idx] <= r[i]) {
                high = low + range;
                break;
            }
            low += range;
        }
        r[idx] = low;
    }
}
