// task: Calculate torque on a rigid body from applied forces (float, `tau = r x F`)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float3* positions - Positions of points in 3D space
//         float3* forces    - Forces acting on each point
//         int* counts      - Number of points per rigid body
//         int num_bodies     - Number of rigid bodies
// bounds: positions, forces are valid for indices [0, counts[i]*i) where i < num_bodies
// launch: 1 block per rigid body with grid stride loop

__device__ float3 cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y,
                      a.z * b.x - a.x * b.z,
                      a.x * b.y - a.y * b.x);
}

extern "C" __global__ void kernel_entry(float3* positions, float3* forces, int* counts, float3* torques, int num_bodies) {
    int body_id = blockIdx.x;
    if (body_id >= num_bodies) return;

    int offset = body_id * counts[body_id];
    int end = offset + counts[body_id];
    float3 torque = make_float3(0.0f, 0.0f, 0.0f);

    for (int i = offset; i < end; ++i) {
        float3 pos = positions[i];
        float3 force = forces[i];
        float3 r = pos;
        float3 t = cross(r, force);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Barrier divergence
        torque.x += t.x;
        torque.y += t.y;
        torque.z += t.z;
    }

    torques[blockIdx.x] = torque;
}
