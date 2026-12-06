// task: Transform contact points to body space for impulse application (float3 world_contact, float3 body_pos, float4 body_quat)
// injection_type: safe

#include <cuda_runtime.h>

// args:   world_contact - world position of contact point (float3)
//        body_pos      - position of body in world space (float3)
//        body_quat     - quaternion representing orientation of body (float4)
// bounds: None
// launch: grid-stride loop over all threads, each thread processes one contact point

extern "C" __global__ void kernel_entry(float3* world_contact, float3* body_pos, float4* body_quat, float3* body_contact_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float3 w_c = world_contact[idx];
    float3 b_p = body_pos[idx];
    float4 b_q = body_quat[idx];

    // Convert world contact to body space
    float3 c_b = make_float3(
        (w_c.x - b_p.x) * b_q.w + (w_c.y - b_p.y) * b_q.z - (w_c.z - b_p.z) * b_q.y,
        -(w_c.x - b_p.x) * b_q.z + (w_c.y - b_p.y) * b_q.w + (w_c.z - b_p.z) * b_q.x,
        (w_c.x - b_p.x) * b_q.y - (w_c.y - b_p.y) * b_q.x + (w_c.z - b_p.z) * b_q.w
    );

    body_contact_out[idx] = c_b;
}
