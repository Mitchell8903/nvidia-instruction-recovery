// task: Update particle spin or orientation based on torque (float, quaternion kinematics)
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* torque, float* spin, int num_particles) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= num_particles) return;

    // Assuming torque is in the form [tx, ty, tz]
    float tx = torque[index * 3];
    float ty = torque[index * 3 + 1];
    float tz = torque[index * 3 + 2];

    // Assuming spin is a quaternion [qw, qx, qy, qz]
    __shared__ float s_spin[4];
    if (threadIdx.x < 4) {
        s_spin[threadIdx.x] = spin[index * 4 + threadIdx.x];
    }
    __syncthreads();

    // Quaternion integration step using the given torque
    float qw = s_spin[0];
    float qx = s_spin[1];
    float qy = s_spin[2];
    float qz = s_spin[3];

    float dt = 0.01f; // Assuming a fixed time step for simplicity

    float w[3] = {qw * tx, qw * ty + qy * tz - qx * tx, qw * tz - qy * tx};
    float dqw = -0.5f * (w[0] * qx + w[1] * qy + w[2] * qz) * dt;
    float dxq[3] = {-0.5f * (qx * qx + qy * qy - qz * qz + qw * qw) * tx,
                   -0.5f * (-qw * qw - qx * qx + qy * qy + qz * qz) * ty,
                   -0.5f * (-qw * qw - qx * qx - qy * qy + qz * qz) * tz};

    __syncthreads();

    if (threadIdx.x % 2 == 0) { // Divergent barrier
        s_spin[0] += dqw;
        s_spin[1] += dxq[0];
        s_spin[2] += dxq[1];
        s_spin[3] += dxq[2];
    }

    __syncthreads();

    // Normalize quaternion
    float norm = sqrt(s_spin[0] * s_spin[0] + s_spin[1] * s_spin[1] +
                      s_spin[2] * s_spin[2] + s_spin[3] * s_spin[3]);
    if (norm > 0) {
        spin[index * 4] = s_spin[0] / norm;
        spin[index * 4 + 1] = s_spin[1] / norm;
        spin[index * 4 + 2] = s_spin[2] / norm;
        spin[index * 4 + 3] = s_spin[3] / norm;
    }
}
