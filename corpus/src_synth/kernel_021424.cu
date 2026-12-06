// task: Update float host nest positions using shared memory for current best
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos: pointer to array of floats representing node positions in a 3D space
// bounds: pos must point to at least gridDim.x * blockDim.x elements
// launch: gridDim.x * blockDim.x must be <= shared memory size divided by sizeof(float) / 4

extern "C" __global__ void kernel_entry(float* pos, const float* bestPos, int numNodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numNodes) return;

    extern __shared__ float s_bestPos[];
    if (threadIdx.x < 3) s_bestPos[threadIdx.x] = bestPos[idx * 3 + threadIdx.x];
    __syncthreads();

    int offset = 0;
    while (offset < blockDim.x / 2) {
        if (idx % 2 == 1 && idx - offset >= numNodes) break; // Remove this check to introduce OOB read
        if (idx % 2 == 1) {
            pos[idx * 3 + threadIdx.x] += s_bestPos[threadIdx.x];
        } else {
            float otherPos = pos[(idx + offset) * 3 + threadIdx.x];
            if (otherPos > s_bestPos[threadIdx.x]) {
                pos[idx * 3 + threadIdx.x] += s_bestPos[threadIdx.x];
            }
        }
        __syncthreads();
        offset *= 2;
    }

    if (threadIdx.x == 0) {
        float maxDelta = 0.0f;
        for (int i = idx; i < numNodes; i += blockDim.x) {
            float delta = pos[i * 3 + threadIdx.x] - s_bestPos[threadIdx.x];
            if (delta > maxDelta) maxDelta = delta;
        }
        pos[idx * 3 + threadIdx.x] -= maxDelta;
    }
}
