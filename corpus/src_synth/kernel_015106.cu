// task: Merge track segments from different track finders (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   tracks1: input tracks from finder 1, tracks2: input tracks from finder 2, mergedTracks: output merged tracks
// bounds: tracks1 and tracks2 have at least minSize elements each, mergedTracks has enough space for all elements
// launch: grid size must be at least (ceil(minSize / blockDim.x)) in x dimension

extern "C" __global__ void kernel_entry(float* tracks1, float* tracks2, float* mergedTracks, int minSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < minSize) {
        mergedTracks[idx] = tracks1[idx];  // Remove atomicAdd and use plain non-atomic write
    }
}
