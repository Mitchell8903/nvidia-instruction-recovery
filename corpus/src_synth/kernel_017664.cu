// task: Calculate N geometric Jacobians for a general N-DOF manipulator (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int N, float* q, float* J) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Shared memory to store joint angles and Jacobian elements
    __shared__ float shared_q[256];
    __shared__ float shared_J[256][3];

    // Load data into shared memory
    shared_q[threadIdx.x] = q[idx];
    __syncthreads();

    // Compute the geometric Jacobian for each joint
    if (idx == 0) {
        shared_J[threadIdx.x][0] = cos(shared_q[0]);
        shared_J[threadIdx.x][1] = -sin(shared_q[0]);
        shared_J[threadIdx.x][2] = 0.0f;
    } else {
        for (int i = 0; i <= idx; ++i) { // Change from i < idx to i <= idx
            float c = cos(shared_q[i]);
            float s = sin(shared_q[i]);
            int offset = i * 3;
            shared_J[threadIdx.x][0] += -c * shared_J[idx][1] + s * shared_J[idx][2];
            shared_J[threadIdx.x][1] *= -s;
            shared_J[threadIdx.x][2] *= c;
        }
    }

    __syncthreads();

    // Store the Jacobian in global memory
    J[idx] = shared_J[threadIdx.x][0];
    if (idx > 0) {
        J[N + idx] = shared_J[threadIdx.x][1];
        J[2 * N + idx] = shared_J[threadIdx.x][2];
    }
}
