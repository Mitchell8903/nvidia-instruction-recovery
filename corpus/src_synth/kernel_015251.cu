// task: Count `int` particles within a cylindrical region using `warp-level` filtering.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   p: pointer to array of particles, r: radius, h: height
// bounds: grid is at least 32x1
// launch: at least one block; blocks are aligned to warp size

extern "C" __global__ void kernel_entry(int* p, int r, int h) {
    const int tid = threadIdx.x;
    const int wid = tid / warpSize;

    // Warp-level filtering
    __shared__ int s_count[32];
    s_count[tid] = 0;

    for (int i = wid; i < gridDim.x * blockDim.x; i += blockDim.x) {
        if (i >= r) break; // Early exit if index out of bounds

        const int px = p[i * 3 + 0];
        const int py = p[i * 3 + 1];
        const int pz = p[i * 3 + 2];

        if (px * px + pz * pz <= r * r && abs(py) <= h / 2) {
            s_count[tid]++;
        }
    }

    // Reduction within warp
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        if (tid < offset) {
            s_count[tid] += s_count[tid + offset];
        }
        __syncwarp();
    }

    // Remove sync thread to introduce race condition
    // __syncthreads();

    // Write result to global memory
    if (wid == 0) {
        atomicAdd(p, s_count[0]);
    }
}
