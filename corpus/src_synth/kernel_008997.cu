// task: Calculate sequence divergence using Jukes-Cantor model (float, DNA)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   a (input sequence 1), b (input sequence 2), out (output divergence), len (sequence length)
// bounds: len > 0, a and b are valid pointers to sequences of at least len elements
// launch: grid stride loop with no assumptions on block size

__device__ float jukes_cantor_distance(float a, float b) {
    if (a == b) return 0.0f;
    float p = 1.0f - powf(4.0f / 3.0f, a);
    return -log(p / 3.0f) * 3.0f / 4.0f;
}

extern "C" __global__ void kernel_entry(const float* a, const float* b, float* out, int len) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) return;

    // Inject WAW data race by removing the atomic write
    out[idx] = jukes_cantor_distance(a[idx], b[idx]);  // Removed atomicAdd here
}
