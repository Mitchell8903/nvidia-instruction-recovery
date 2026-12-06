// task: Perform track finding using a segment-based approach with warp primitives (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   tracks: pointer to an array of tracks
// bounds: tracks is at least one element long
// launch: grid-stride loop, 1 block per track
extern "C" __global__ void kernel_entry(float* tracks) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int tidx = bid * blockDim.x + tid;

    // Remove the if guard that serialises writes from multiple threads to one slot
    tracks[tidx] = 0.0f; // Placeholder calculation

    // Introduce a second write by another thread to the same address
    if (tid == 1) {
        tracks[tidx] = 1.0f;
    }
}
