// task: Update a set of camera poses using velocity and angular velocity (float, SE3 kinematics).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   poses: pointer to camera poses, velocities: pointer to linear velocities, angular_vels: pointer to angular velocities, dt: time step, num_poses: number of camera poses
// bounds: poses and velocities must be aligned; num_poses > 0; dt > 0
// launch: gridDim.x * blockDim.x >= num_poses

__device__ void update_pose(float* pose, const float* velocity, const float* angular_vel, float dt) {
    float4 t = {pose[3], pose[7], pose[11], 1.0f};
    float3 v = {velocity[0], velocity[1], velocity[2]};
    float3 w = {angular_vel[0], angular_vel[1], angular_vel[2]};

    // Update translation
    t.x += v.x * dt;
    t.y += v.y * dt;
    t.z += v.z * dt;

    // Update rotation using Rodrigues' formula
    float w_norm = sqrtf(w.x * w.x + w.y * w.y + w.z * w.z);
    if (w_norm > 1e-6) {
        float s = sinf(w_norm * dt / 2.0f);
        float c = cosf(w_norm * dt / 2.0f);
        float3 axis = {w.x / w_norm, w.y / w_norm, w.z / w_norm};
        float4 r = {axis.x * s, axis.y * s, axis.z * s, c};

        // Apply rotation to translation
        t.x = t.x * r.w - (r.x * t.y + r.y * t.z) * 2.0f;
        t.y = t.y * r.w - (r.y * t.z + r.z * t.x) * 2.0f;
        t.z = t.z * r.w - (r.z * t.x + r.x * t.y) * 2.0f;

        // Normalize rotation
        float rn_norm = sqrtf(t.x * t.x + t.y * t.y + t.z * t.z);
        if (rn_norm > 1e-6) {
            t.x /= rn_norm;
            t.y /= rn_norm;
            t.z /= rn_norm;
        }
    }

    // Store updated pose
    // Introduce WAW data race by removing the conditional guard and using a plain non-atomic write
    pose[3] = t.x; // WAW: multiple threads can write to this address
    pose[7] = t.y; // WAW: multiple threads can write to this address
    pose[11] = t.z; // WAW: multiple threads can write to this address
}

extern "C" __global__ void kernel_entry(float* poses, const float* velocities, const float* angular_vels, float dt, int num_poses) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_poses) {
        update_pose(poses + idx * 12, velocities + idx * 3, angular_vels + idx * 3, dt);
    }
}
