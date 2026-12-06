// task: Compute FABRIK IK for N 3-segment chains with `float` precision, in-place update of joint positions
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   chain_count - number of 3-segment chains
//         segments - input array of N * 9 floats representing the segment lengths (3 per chain)
//         joints - input/output array of N * 12 floats, where each row contains the initial joint positions (4 for each 3-segment chain)
// bounds: chain_count > 0, segments[i] > 0 for all i
// launch: gridDim.x = ceil(chain_count / blockDim.x)

extern "C" __global__ void kernel_entry(int chain_count, const float* segments, float* joints) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chain_count) return;

    const float* seg = &segments[idx * 9];
    float* joint = &joints[idx * 12];

    // Forward pass
    for (int i = 0; i < 3; ++i) {
        int j = 4 + i;
        int k = 8 + i;
        if (j >= 12 || k >= 12) break;

        float dx = joint[j] - joint[i];
        float dy = joint[j+1] - joint[i+1];
        float dz = joint[j+2] - joint[i+2];
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        if (dist < seg[3*i]) {
            float scale = seg[3*i] / dist;
            joint[j] -= scale * dx; // WAW race here
            joint[j+1] -= scale * dy; // WAW race here
            joint[j+2] -= scale * dz; // WAW race here
        } else if (i != 0) {
            float scale = (dist - seg[3*(i-1)]) / dist;
            joint[j] += scale * dx;
            joint[j+1] += scale * dy;
            joint[j+2] += scale * dz;
        }
    }

    // Backward pass
    for (int i = 2; i >= 0; --i) {
        int j = 4 + i;
        int k = 8 + i;
        if (j >= 12 || k >= 12) break;

        float dx = joint[j] - joint[i];
        float dy = joint[j+1] - joint[i+1];
        float dz = joint[j+2] - joint[i+2];
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        if (dist < seg[3*i]) {
            float scale = seg[3*i] / dist;
            joint[j] -= scale * dx; // WAW race here
            joint[j+1] -= scale * dy; // WAW race here
            joint[j+2] -= scale * dz; // WAW race here
        } else if (i != 2) {
            float scale = (dist - seg[3*(i+1)]) / dist;
            joint[j] += scale * dx;
            joint[j+1] += scale * dy;
            joint[j+2] += scale * dz;
        }
    }
}
