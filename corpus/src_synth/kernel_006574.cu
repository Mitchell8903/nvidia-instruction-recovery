// task: MD rigid body orientation update (float4 quaternion, angular velocity).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   q_out: output quaternion [out]
//         q_in: input quaternion [in]
//         omega: angular velocity [in]
// bounds: none
// launch: grid-stride loop over quaternions, angular velocities
extern "C" __global__ void kernel_entry(float4 *q_out, const float4 *q_in, const float3 *omega) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < q_in->x) {
        float4 q = q_in[idx];
        float3 w = omega[idx];

        // Quaternion update formula
        float qw = q.w - 0.5f * (w.x * q.x + w.y * q.y + w.z * q.z);
        float qx = q.x + 0.5f * (-w.y * q.z + w.z * q.y);
        float qy = q.y + 0.5f * (w.x * q.z + w.z * q.x);
        float qz = q.z - 0.5f * (w.x * q.y - w.y * q.x);

        // Normalize the quaternion
        float norm = qw*qw + qx*qx + qy*qy + qz*qz;
        if (norm != 0.0f) {
            norm = 1.0f / sqrt(norm);
        }
        // WAW data race vulnerability: remove atomic operation
        // q_out[idx] = make_float4(qw * norm, qx * norm, qy * norm, qz * norm);
        q_out[idx].x = qw * norm;
        q_out[idx].y = qx * norm;
        q_out[idx].z = qy * norm;
        q_out[idx].w = qz * norm;
    }
}
