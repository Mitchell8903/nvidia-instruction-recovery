// task: Room impulse response (RIR) generation from path segments (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   p: pointer to path segment data, n: number of segments, dt: time step between samples, h: output buffer
// bounds: n > 0, dt > 0, h has enough space for all impulse responses
// launch: grid-stride loop over segments, block size determines parallelism per segment

__device__ float path_segment_response(const float* p, int n, float dt) {
    float response = 0.0f;
    for (int i = 0; i < n; ++i) { // Remove bounds check
        response += p[i] * expf(-p[i + 1] / dt); // Shift index by +1
    }
    return response;
}

extern "C" __global__ void kernel_entry(const float* paths, int* segment_lengths, float dt, float* h, int num_segments) {
    const int seg_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (seg_id < num_segments) {
        const int n = segment_lengths[seg_id];
        const float response = path_segment_response(paths + seg_id * 2, n, dt);
        h[seg_id] = response;
    }
}
