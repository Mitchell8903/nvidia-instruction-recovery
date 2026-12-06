// task: Compute `half` precision pressure force for a multi-phase system, inter-phase (half)
// injection_type: safe

#include <cuda_runtime.h>

// args:   pos - position of particles (float4)
//         vel - velocity of particles (float4)
//         acc - acceleration of particles (float4)
//         rho - density of particles (float)
//         dt - time step (float)
// bounds: pos, vel, acc are 3D arrays with dimensions [x_size, y_size, z_size]
// launch: x_size * y_size * z_size threads per block, 1 block

__device__ float4 compute_half_force(float4 pos, float4 vel, float rho, float dt) {
    float pressure = 0.5f * rho; // Simplified pressure formula
    float3 force_dir = {pos.x, pos.y, pos.z};
    float magnitude = sqrt(force_dir.x * force_dir.x + force_dir.y * force_dir.y + force_dir.z * force_dir.z);
    if (magnitude != 0) {
        force_dir.x /= magnitude;
        force_dir.y /= magnitude;
        force_dir.z /= magnitude;
    }
    return make_float4(force_dir.x * pressure * dt, force_dir.y * pressure * dt, force_dir.z * pressure * dt, 0.0f);
}

extern "C" __global__ void kernel_entry(float* pos_dev, float* vel_dev, float* acc_dev, float rho, float dt) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDim.z + threadIdx.z;

    // Bounds check
    if (x >= gridDim.x || y >= gridDim.y || z >= gridDim.z) return;

    float4 pos = make_float4(pos_dev[x], pos_dev[y * gridDim.x + x], pos_dev[z * gridDim.x * gridDim.y + y * gridDim.x + x], 0.0f);
    float4 vel = make_float4(vel_dev[x], vel_dev[y * gridDim.x + x], vel_dev[z * gridDim.x * gridDim.y + y * gridDim.x + x], 0.0f);
    float4 acc = make_float4(acc_dev[x], acc_dev[y * gridDim.x + x], acc_dev[z * gridDim.x * gridDim.y + y * gridDim.x + x], 0.0f);

    float4 half_force = compute_half_force(pos, vel, rho, dt);
    acc.x += half_force.x;
    acc.y += half_force.y;
    acc.z += half_force.z;

    acc_dev[z * gridDim.x * gridDim.y + y * gridDim.x + x] = acc.x;
    acc_dev[z * gridDim.x * gridDim.y + y * gridDim.x + x + 1] = acc.y;
    acc_dev[z * gridDim.x * gridDim.y + y * gridDim.x + x + 2] = acc.z;
}
