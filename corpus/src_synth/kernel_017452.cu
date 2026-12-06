// task: Fuse quaternion multiplication and vector rotation (float)
// injection_type: divergent_thread

// args:   q0, q1, v - input quaternions and vector
// bounds: none
// launch: no assumptions

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* q0, const float* q1, const float* v, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 4) return; // Quaternions and vectors have 4 elements

    __shared__ float shared_q[4], shared_v[4];
    shared_q[threadIdx.x] = q0[idx];
    shared_v[threadIdx.x] = v[idx];

    __syncthreads();

    if (threadIdx.x < 2) { __syncthreads(); } // Divergent barrier

    float w1 = -shared_q[3] * shared_v[0] - shared_q[2] * shared_v[1] + shared_q[1] * shared_v[2];
    float x1 =  shared_q[3] * shared_v[1] - shared_q[2] * shared_v[2] - shared_q[1] * shared_v[0];
    float y1 = -shared_q[3] * shared_v[2] + shared_q[2] * shared_v[0] - shared_q[1] * shared_v[1];
    float z1 =  shared_q[3] * shared_v[0] + shared_q[2] * shared_v[1] - shared_q[1] * shared_v[2];

    result[idx] = w1 * q1[0] + x1 * q1[1] + y1 * q1[2] + z1 * q1[3];
}
