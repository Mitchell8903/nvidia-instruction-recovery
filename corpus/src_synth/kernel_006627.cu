// task: Direct N-body force accumulation to AoS struct (float3 force, float3 position).
// injection_type: divergent_thread

#include <cuda_runtime.h>

struct Body {
    float3 force;
    float3 position;
};

extern "C" __global__ void kernel_entry(Body* bodies, const int numBodies) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numBodies) {
        return;
    }

    Body& body = bodies[idx];
    float3 netForce = {0.0f, 0.0f, 0.0f};

    for (int j = 0; j < numBodies; ++j) {
        if (idx == j) continue;

        const Body& otherBody = bodies[j];
        float3 r = {otherBody.position.x - body.position.x,
                     otherBody.position.y - body.position.y,
                     otherBody.position.z - body.position.z};
        float dist2 = r.x * r.x + r.y * r.y + r.z * r.z;
        if (dist2 <= 0.0f) continue;

        float forceMag = 1.0f / dist2; // Simplified gravitational constant
        netForce.x += r.x * forceMag;
        netForce.y += r.y * forceMag;
        netForce.z += r.z * forceMag;
    }

    if (idx % 2 == 0) {
        __syncthreads();
    }

    body.force = netForce;
}
