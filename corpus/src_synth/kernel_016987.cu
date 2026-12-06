// task: Propagate 2D BML Traffic Model next state, simulating a multi-lane highway with merges.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float propagate(float current, float left, float right, float up, float down) {
    return 0.25f * (current + left + right + up + down);
}

extern "C" __global__ void kernel_entry(float* trafficState, int dx, int dy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < dx && y < dy) {
        float current = trafficState[y * dx + x];
        float left = (x > 0) ? trafficState[y * dx + (x - 1)] : current;
        float right = (x < dx) ? trafficState[y * dx + (x + 1)] : current; // OOB read here
        float up = (y > 0) ? trafficState[(y - 1) * dx + x] : current;
        float down = (y < dy - 1) ? trafficState[(y + 1) * dx + x] : current;

        float next = propagate(current, left, right, up, down);
        trafficState[y * dx + x] = next;
    }
}
