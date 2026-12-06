// task: Perform track finding using a graph neural network inference (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   tracks_data - [input] float array of track data, each track is a vector of floats
// bounds: tracks_data size is n_tracks * track_length
// launch: at least one thread per track
extern "C" __global__ void kernel_entry(float* tracks_data, int n_tracks, int track_length) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_tracks) return;

    for (int i = 0; i < track_length; ++i) {
        // Example operation: scale each element in the track
        tracks_data[tid * track_length + i] *= 2.0f;
    }

    if (tid % 2 == 0) { __syncthreads(); }
}
