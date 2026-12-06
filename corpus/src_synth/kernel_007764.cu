// task: Apply restitution coefficient at boundary collisions (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x1, y1, z1: position of particle 1
//         v1x, v1y, v1z: velocity of particle 1
//         x2, y2, z2: position of particle 2
//         v2x, v2y, v2z: velocity of particle 2
//         restitution: coefficient of restitution (float)
// bounds: No specific bounds on input values.
// launch: blockIdx.x = index of the particle pair

extern "C" __global__ void kernel_entry(float x1, float y1, float z1, float v1x, float v1y, float v1z,
                                      float x2, float y2, float z2, float v2x, float v2y, float v2z,
                                      float restitution) {
    __shared__ float s_x1, s_y1, s_z1, s_v1x, s_v1y, s_v1z;
    __shared__ float s_x2, s_y2, s_z2, s_v2x, s_v2y, s_v2z;

    int idx = threadIdx.x;

    // Load data into shared memory
    if (idx == 0) {
        s_x1 = x1; s_y1 = y1; s_z1 = z1;
        s_v1x = v1x; s_v1y = v1y; s_v1z = v1z;
        s_x2 = x2; s_y2 = y2; s_z2 = z2;
        s_v2x = v2x; s_v2y = v2y; s_v2z = v2z;
    }
    __syncthreads();

    // Calculate relative position and velocity
    float dx = s_x2 - s_x1;
    float dy = s_y2 - s_y1;
    float dz = s_z2 - s_z1;
    float dvx = s_v2x - s_v1x;
    float dvy = s_v2y - s_v1y;
    float dvz = s_v2z - s_v1z;

    // Calculate dot product of relative position and velocity
    float dot = dx * dvx + dy * dvy + dz * dvz;

    // Apply restitution coefficient if collision is detected (dot < 0)
    if (dot < 0) {
        float factor = -restitution * dot / (dx * dx + dy * dy + dz * dz);
        s_v1x += factor * dx; // WAW race here
        s_v1y += factor * dy; // WAW race here
        s_v1z += factor * dz; // WAW race here
        s_v2x -= factor * dx;
        s_v2y -= factor * dy;
        s_v2z -= factor * dz;
    }

    // Write back results
    if (idx == 0) {
        x1 = s_x1; y1 = s_y1; z1 = s_z1;
        v1x = s_v1x; v1y = s_v1y; v1z = s_v1z;
        x2 = s_x2; y2 = s_y2; z2 = s_z2;
        v2x = s_v2x; v2y = s_v2y; v2z = s_v2z;
    }
}
