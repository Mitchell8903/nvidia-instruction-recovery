// task: Generate random uniform numbers for half precision (for dropout)
// injection_type: war_data_race

// args:   seed: int, count: int, out: float*
// bounds: seed >= 0, count > 0
// launch: grid-stride loop, shared memory not used

extern "C" __global__ void kernel_entry(int seed, int count, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    unsigned int local_seed = seed ^ (unsigned int)idx;
    for (int i = 0; i < 4; ++i) {
        local_seed *= 1664525u;
        local_seed += 1013904223u;
        // Removed __syncthreads()
        out[idx * 4 + i] = float(local_seed >> 8) / 65536.0f;
    }
}
