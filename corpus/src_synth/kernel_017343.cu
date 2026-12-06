// task: Linearly interpolate between two quaternions (slerp) (float4 q1, q2, float t, float4 result)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   q1: starting quaternion, q2: ending quaternion, t: interpolation parameter [0, 1], result: interpolated quaternion
// bounds: q1 and q2 must be unit quaternions, t must be in the range [0, 1]
// launch: <launch contract>

extern "C" __global__ void kernel_entry(float4* q1, float4* q2, float* t, float4* result, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float4 q1v = q1[idx];
    float4 q2v = q2[idx];
    float tval = t[idx];

    // Compute dot product
    float dot = q1v.x * q2v.x + q1v.y * q2v.y + q1v.z * q2v.z + q1v.w * q2v.w;

    // If the dot product is negative, invert one quaternion to avoid crossing through the back of the sphere
    if (dot < 0) {
        q2v.x = -q2v.x;
        q2v.y = -q2v.y;
        q2v.z = -q2v.z;
        q2v.w = -q2v.w;
        dot = -dot;
    }

    // Clamp dot to prevent numerical instability
    dot = max(min(dot, 1.0f), -1.0f);

    // Compute interpolation coefficients
    float cos_theta = dot;
    float sin_theta = sqrt(1.0f - dot * dot);
    float theta = atan2(sin_theta, cos_theta);

    if (sin_theta == 0) {
        // Quaternions are identical or opposite; linearly interpolate between components
        result[idx].x = q1v.x + tval * (q2v.x - q1v.x);
        result[idx].y = q1v.y + tval * (q2v.y - q1v.y);
        result[idx].z = q1v.z + tval * (q2v.z - q1v.z);
        result[idx].w = q1v.w + tval * (q2v.w - q1v.w);
    } else {
        // Normal Slerp interpolation
        float s0 = sin((1.0f - tval) * theta) / sin_theta;
        float s1 = sin(tval * theta) / sin_theta;
        result[idx].x = s0 * q1v.x + s1 * q2v.x;
        result[idx].y = s0 * q1v.y + s1 * q2v.y;
        result[idx].z = s0 * q1v.z + s1 * q2v.z;
        result[idx].w = s0 * q1v.w + s1 * q2v.w;
    }

    // Normalize the resulting quaternion
    float length = sqrt(result[idx].x * result[idx].x + result[idx].y * result[idx].y +
                      result[idx].z * result[idx].z + result[idx].w * result[idx].w);
    result[idx].x /= length;
    result[idx].y /= length;
    result[idx].z /= length;
    result[idx].w /= length;

    // Out-of-bounds write
    result[idx + 1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); // Incorrect: writes to out of bounds index
}
