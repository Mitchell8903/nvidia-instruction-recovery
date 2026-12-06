// task: Update float whale positions for search for prey (random agent)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   pos: float pointer to whale positions [N*2] x, y
// bounds: N > 0, grid stride loop
// launch: N blocks of 1 thread per block

extern "C" __global__ void kernel_entry(float* pos, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        // Update whale position randomly
        float dx = __sinf(idx); // Simulating random movement
        float dy = __cosf(idx);
        pos[idx * 2] = dx; // Non-atomic write to x-coordinate
        pos[idx * 2 + 1] = dy; // Non-atomic write to y-coordinate
    }
}
