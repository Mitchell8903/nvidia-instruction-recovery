// task: In-place pre-emphasis with warp-level processing for float frame chunks
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   frames: pointer to input and output frames [float*], nframes: number of frames [int], alpha: pre-emphasis factor [float]
// bounds: 0 <= i < nframes, -1 < alpha < 1
// launch: (nframes + 31) / 32 * 32 threads

extern "C" __global__ void kernel_entry(float* frames, int nframes, float alpha) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gsize = blockDim.x;

    __shared__ float s_frames[32];

    // Load data into shared memory
    int idx = gsize * bid + tid;
    if (idx < nframes) {
        s_frames[tid] = frames[idx];
    } else {
        s_frames[tid] = 0.0f; // Boundary condition
    }

    // Warp-level pre-emphasis
    for (int w = tid; w < 32; w += warpSize) {
        if (w > 0) {
            s_frames[w] -= alpha * s_frames[w - 1];
        }
    }

    // Store data back to global memory
    if (idx < nframes) {
        frames[idx] = s_frames[tid];
    }
}
