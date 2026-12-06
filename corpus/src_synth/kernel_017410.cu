// task: Slerp interpolation for N quaternion pairs (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   q1[N][4]: input quaternions 1
//         q2[N][4]: input quaternions 2
//         t[N]:    interpolation parameters [0, 1]
//         result[N][4]: output interpolated quaternions
// bounds: N > 0
// launch: grid stride loop; handle varying N safely

__device__ float dot(float a[4], float b[4]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

__device__ void slerp(float q1[4], float q2[4], float t, float result[4]) {
    float cos_theta = dot(q1, q2);
    
    if (cos_theta < 0) {
        q2[0] = -q2[0];
        q2[1] = -q2[1];
        q2[2] = -q2[2];
        q2[3] = -q2[3];
        cos_theta = -cos_theta;
    }
    
    if (cos_theta > 0.95) {
        result[0] = q1[0] + t * (q2[0] - q1[0]);
        result[1] = q1[1] + t * (q2[1] - q1[1]);
        result[2] = q1[2] + t * (q2[2] - q1[2]);
        result[3] = q1[3] + t * (q2[3] - q1[3]);
    } else {
        float sin_theta = sqrt(1.0 - cos_theta * cos_theta);
        float omega = atan2(sin_theta, cos_theta);
        float s0 = sin((1.0 - t) * omega) / sin_theta;
        float s1 = sin(t * omega) / sin_theta;
        
        result[0] = q1[0] * s0 + q2[0] * s1;
        result[1] = q1[1] * s0 + q2[1] * s1;
        result[2] = q1[2] * s0 + q2[2] * s1;
        result[3] = q1[3] * s0 + q2[3] * s1;
    }
}

extern "C" __global__ void kernel_entry(float* q1, float* q2, float* t, float* result, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < N) {
        slerp(q1 + 4 * idx, q2 + 4 * idx, t[idx], result + 4 * idx);
    }
}
