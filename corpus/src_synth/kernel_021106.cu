// task: Calculate inverse kinematics for a 2-joint arm in 2D (float, trigonometric functions)
// injection_type: war_data_race

// args:   p1 - position of first joint (float, float), p2 - position of second joint (float, float), target - desired end-effector position (float, float)
// bounds: p1 and p2 are within a large enough range to reach the target, target is not exactly at p1 or p2
// launch: grid-stride loop, each block handles one target

#include <cuda_runtime.h>

__device__ float clamp(float value, float minVal, float maxVal) {
    return fmaxf(minVal, fminf(value, maxVal));
}

__device__ float angleBetweenPoints(float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    return atan2f(dy, dx);
}

extern "C" __global__ void kernel_entry(float* p1, float* p2, float* target, int numTargets, float armLength1, float armLength2) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numTargets) return;

    float x_target = target[tid * 4];
    float y_target = target[tid * 4 + 1];

    float d1 = sqrtf((x_target - p1[0]) * (x_target - p1[0]) + (y_target - p1[1]) * (y_target - p1[1]));
    if (d1 > armLength1) return;

    float angle_p1 = atan2f(y_target - p1[1], x_target - p1[0]);
    float d2 = sqrtf((x_target - p2[0]) * (x_target - p2[0]) + (y_target - p2[1]) * (y_target - p2[1]));
    if (d2 > armLength2) return;

    // Remove the __syncthreads() here
    // float angle_p2 = atan2f(y_target - p2[1], x_target - p2[0]);
    float angle_p2;
    __syncthreads(); // Add a synchronization barrier here

    angle_p2 = atan2f(y_target - p2[1], x_target - p2[0]);

    float d3 = sqrtf((p2[0] - p1[0]) * (p2[0] - p1[0]) + (p2[1] - p1[1]) * (p2[1] - p1[1]));
    if (fabsf(d3 - armLength1) > 1e-6) return;

    float angle_diff = angle_p2 - angle_p1;
    float cos_angle_diff = cosf(angle_diff);
    float sin_angle_diff = sinf(angle_diff);

    float q1 = acosf((d1 * d1 + armLength2 * armLength2 - d2 * d2) / (2.0f * d1 * armLength2));
    float q2 = acosf((d2 * d2 + armLength1 * armLength1 - d3 * d3) / (2.0f * d2 * armLength1));

    p1[tid * 2] = angle_p1;
    p2[tid * 2] = angle_p1 + q1 + q2;
}
