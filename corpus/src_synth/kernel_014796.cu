// task: Generate uniform float numbers (Threefry4x32-20) and fuse with a clamp operation (min(max(rand, A), B)).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ uint threefry4x32_20(uint x[16]) {
    for (int i = 0; i < 20; ++i) {
        x[i] += x[(i + 5) % 16];
        x[(i + 7) % 16] ^= x[i];
        uint v = x[(i + 13) % 16];
        v *= 0x8baa642d;
        x[(i + 13) % 16] = v ^ x[(i + 15) % 16];
    }
    return x[0];
}

__device__ float clamp(float value, float minVal, float maxVal) {
    if (value < minVal) return minVal;
    if (value > maxVal) return maxVal;
    return value;
}

extern "C" __global__ void kernel_entry(char* output, const char* A, const char* B, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(N)) return;

    uint seed[16] = {0}; // Initialize seed with 0
    seed[idx % 16] = static_cast<uint>(A[idx]);
    seed[(idx / 16) % 16] = static_cast<uint>(B[idx]);

    uint randNum = threefry4x32_20(seed);
    float result = clamp(static_cast<float>(randNum) * (1.0f / 4294967295.0f), -1.0f, 1.0f);

    output[idx] = static_cast<char>(result * 128.0f + 128.0f);
}
