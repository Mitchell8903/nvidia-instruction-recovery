// task: Compute angular velocity of molecules using quaternion representation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   q1: input quaternion 1, q2: input quaternion 2, dt: time difference
// bounds: q1 and q2 are properly normalized quaternions, dt > 0
// launch: grid stride loop over q1 and q2 with stride == blockDim.x

extern "C" __global__ void kernel_entry(float* q1, float* q2, float* angular_velocity, int N, float dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Extract elements of quaternions
    float q1w = q1[idx * 4];
    float q1x = q1[idx * 4 + 1];
    float q1y = q1[idx * 4 + 2];
    float q1z = q1[idx * 4 + 3];

    float q2w = q2[idx * 4];
    float q2x = q2[idx * 4 + 1];
    float q2y = q2[idx * 4 + 2];
    float q2z = q2[idx * 4 + 3];

    // Compute quaternion difference
    float qw = q1w * q2w - q1x * q2x - q1y * q2y - q1z * q2z;
    float qx = q1w * q2x + q1x * q2w + q1y * q2z - q1z * q2y;
    float qy = q1w * q2y - q1x * q2z + q1y * q2w + q1z * q2x;
    float qz = q1w * q2z + q1x * q2y - q1y * q2x + q1z * q2w;

    // Normalize the difference quaternion
    float norm = sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (norm == 0.0f) {
        angular_velocity[idx * 3] = 0.0f;
        angular_velocity[idx * 3 + 1] = 0.0f;
        angular_velocity[idx * 3 + 2] = 0.0f;
        return;
    }

    qw /= norm;
    qx /= norm;
    qy /= norm;
    qz /= norm;

    // Convert quaternion to Euler angles (zyx)
    float sy = sqrt(qy * qy + qz * qz);
    bool singular = sy > 1e-6f;
    float x, y, z;
    if (!singular) {
        x = atan2(-qz * qx + qw * qy, 0.5f - qy * qy - qz * qz);
        y = asin(2.0f * (qx * qz + qw * qy));
        z = atan2(qz * qx + qw * qy, 0.5f - qx * qx - qy * qy);
    } else {
        x = atan2(-qy * qz + qw * qx, 0.5f - qx * qx - qy * qy);
        y = asin(2.0f * (qx * qz + qw * qy));
        z = 0.0f;
    }

    // Compute angular velocity
    __syncthreads(); // Remove this to introduce the race
    angular_velocity[idx * 3] = x / dt;
    angular_velocity[idx * 3 + 1] = y / dt;
    angular_velocity[idx * 3 + 2] = z / dt;
}
