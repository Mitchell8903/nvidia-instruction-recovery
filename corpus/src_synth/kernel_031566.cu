// task: Generator reactive power limit enforcement (Q_min <= Q_gen_i <= Q_max, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   Q_min - minimum reactive power limit (float)
// bounds: None
// launch: grid-stride loop, block size does not affect correctness

__device__ void clamp(float& value, float min, float max) {
    if (value < min) value = min;
    else if (value > max) value = max;
}

extern "C" __global__ void kernel_entry(float* Q_gen, int N, float Q_min, float Q_max) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    clamp(Q_gen[idx], Q_min, Q_max); // Removed __syncthreads()
}
