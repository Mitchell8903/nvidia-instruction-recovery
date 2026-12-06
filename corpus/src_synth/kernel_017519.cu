// task: Convert N rotation matrices to axis-angle representations using `float` and `atan2f`
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* rotation_matrices, float* axis_angles, int N) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    const float* R = &rotation_matrices[idx * 9];
    float xx = R[0] * R[0], xy = R[0] * R[1], xz = R[0] * R[2];
    float yx = R[1] * R[0], yy = R[1] * R[1], yz = R[1] * R[2];
    float zx = R[2] * R[0], zy = R[2] * R[1], zz = R[2] * R[2];

    float trace = xx + yy + zz;
    if (trace > 0) {
        float s = sqrtf(trace + 1);
        axis_angles[idx * 3 + 0] = atan2f(R[5] - R[7], s); // WAW race here
        axis_angles[idx * 3 + 1] = atan2f(R[6] - R[2], s);
        axis_angles[idx * 3 + 2] = atan2f(R[1] - R[4], s);
    } else if (xx > yy && xx > zz) {
        float s = sqrtf(1.0f + xx - yy - zz);
        axis_angles[idx * 3 + 0] = 0.5f * s;
        axis_angles[idx * 3 + 1] = atan2f(R[8] - R[6], 0.5f * (R[0] + R[4]));
        axis_angles[idx * 3 + 2] = atan2f(R[7] - R[1], 0.5f * (R[0] + R[4]));
    } else if (yy > zz) {
        float s = sqrtf(1.0f + yy - xx - zz);
        axis_angles[idx * 3 + 0] = atan2f(R[7] - R[5], 0.5f * (R[1] + R[3]));
        axis_angles[idx * 3 + 1] = 0.5f * s;
        axis_angles[idx * 3 + 2] = atan2f(R[6] - R[8], 0.5f * (R[1] + R[3]));
    } else {
        float s = sqrtf(1.0f + zz - xx - yy);
        axis_angles[idx * 3 + 0] = atan2f(R[6] - R[4], 0.5f * (R[2] + R[8]));
        axis_angles[idx * 3 + 1] = atan2f(R[8] - R[7], 0.5f * (R[2] + R[8]));
        axis_angles[idx * 3 + 2] = 0.5f * s;
    }
}
