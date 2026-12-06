// task: Compute squared length of quaternion (float4 quat, float length_sq)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float4 *quats, float *length_sqs, int num_quats) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float q0 = quats[idx].x;
    float q1 = quats[idx].y;
    float q2 = quats[idx].z;
    float q3 = quats[idx].w;

    float length_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
    
    length_sqs[idx] = length_sq; // OOB WRITE: idx should be < num_quats
}
