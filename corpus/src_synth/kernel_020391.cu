// task: Update positions for rigid body molecules using quaternion integration (float, velocity and angular velocity)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos(float3*): Positions of the rigid bodies
//         vel(float3*): Velocities of the rigid bodies
//         ang_vel(float4*): Angular velocities (quaternions) of the rigid bodies
//         dt(float): Time step for integration
// bounds: pos, vel, ang_vel arrays have the same length
// launch: gridDim.x == num_bodies, blockDim.x == 1

extern "C" __global__ void kernel_entry(float3* pos, float3* vel, float4* ang_vel, float dt) {
    int idx = blockIdx.x;
    if (idx >= blockDim.x || idx >= gridDim.x) return;

    // Extract position and velocity
    float3 p = pos[idx];
    float3 v = vel[idx];

    // Extract angular velocity (quaternion)
    float4 w = ang_vel[idx];
    float wx = w.x, wy = w.y, wz = w.z, ww = w.w;

    // Compute angular acceleration (assuming constant torque for simplicity)
    float3 a;
    // Example: a = (0.1f * (wx * v.x + wy * v.y + wz * v.z), 0.2f * (wy * v.x + wz * v.y + wx * v.z), 0.3f * (wz * v.x + wx * v.y + wy * v.z));
    // For simplicity, let's assume a = (0, 0, 0)
    a = make_float3(0.0f, 0.0f, 0.0f);

    // Update angular velocity using explicit Euler integration
    float4 w_new;
    w_new.x = wx + dt * (-2 * ww * wy - 2 * wz * wz);
    w_new.y = wy + dt * (2 * ww * wx - 2 * wz * wx);
    w_new.z = wz + dt * (2 * ww * wy + 2 * wx * wx);
    w_new.w = ww - dt * (2 * wx * wx + 2 * wy * wy + 2 * wz * wz);

    // Update position using velocity
    p.x += v.x * dt;
    p.y += v.y * dt;
    p.z += v.z * dt;

    // Store updated values back to global memory
    pos[idx] = p;
    vel[idx] = v;
    ang_vel[idx] = w_new;
}
