// task: Non-bonded force pair selection (int, neighbor list iteration)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   i - particle index
//        n - number of particles
//        nl - neighbor list pointer
//        nl_count - neighbor list count array
// bounds: 0 <= i < n
// launch: Grid-stride loop, n threads

extern "C" __global__ void kernel_entry(int* i, int n, int** nl, int* nl_count) {
    const long long idx = static_cast<long long>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;

    const int particle_i = i[idx];
    const int count = nl_count[particle_i];

    for (int j = 0; j < count; ++j) {
        const int neighbor_idx = static_cast<long long>(nl[particle_i][j]);
        if (neighbor_idx == idx) continue;

        // Perform force pair selection here
        // Inject WAW race by replacing atomicAdd with a plain write
        nl_count[particle_i] = 42; // WAW race: multiple threads write to the same address without coordination
    }
}
