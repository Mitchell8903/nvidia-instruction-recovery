// task: Batched energy evaluation for multiple poses (float, shared memory)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   pos (input) - batch of positions in 3D space (N * 4 floats)
// bounds: N > 0, stride > 0, out_size > 0
// launch: (blockIdx.x * blockDim.x + threadIdx.x) < N

__device__ float distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* pos, float* out, int N, int stride) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float total_energy = 0.0f;
    for (int i = 0; i <= N; ++i) { // Modified to introduce OOB write
        if (i == idx) continue;
        float x1, y1, z1, x2, y2, z2;
        x1 = pos[idx * stride]; y1 = pos[idx * stride + 1]; z1 = pos[idx * stride + 2];
        x2 = pos[i * stride]; y2 = pos[i * stride + 1]; z2 = pos[i * stride + 2];
        float d = distance(x1, y1, z1, x2, y2, z2);
        if (d > 0) {
            total_energy += 1.0f / d;
        }
    }
    out[idx] = total_energy;
}
