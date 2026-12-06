// task: Apply motor forces to ragdoll joints for animation blending (float3 target_angular_velocity, float strength)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   target_angular_velocity: The desired angular velocity for each joint as a float3
// bounds: target_angular_velocity is valid for all elements in the grid
// launch: Grid-stride loop over joints, with each block processing multiple joints

__device__ float3 calculateForce(float3 currentVelocity, float3 targetVelocity, float strength) {
    float3 velocityDifference = make_float3(
        targetVelocity.x - currentVelocity.x,
        targetVelocity.y - currentVelocity.y,
        targetVelocity.z - currentVelocity.z
    );
    return make_float3(
        strength * velocityDifference.x,
        strength * velocityDifference.y,
        strength * velocityDifference.z
    );
}

extern "C" __global__ void kernel_entry(float* jointForces, float3* targetAngularVelocities, int numJoints, float strength) {
    int jointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (jointIndex >= numJoints) return;

    float3 currentVelocity = make_float3(jointForces[jointIndex * 3],
                                        jointForces[jointIndex * 3 + 1],
                                        jointForces[jointIndex * 3 + 2]);
    float3 targetVelocity = targetAngularVelocities[jointIndex];

    // Missing __syncthreads() here
    float3 force = calculateForce(currentVelocity, targetVelocity, strength);

    jointForces[jointIndex * 3] = force.x;
    jointForces[jointIndex * 3 + 1] = force.y;
    jointForces[jointIndex * 3 + 2] = force.z;
}
