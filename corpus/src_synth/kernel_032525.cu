// task: Ligand conformational search (float, torsion angle rotation, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   q[3*n] = input quaternion, t[n] = target quaternions, o[n] = output angles, n = number of conformations
// bounds: 0 <= q[i*4+j] for all i,j; 0 <= t[i*4+j] for all i,j; 0 <= o[i] for all i
// launch: gridDim.x * blockDim.x >= n

__device__ float dot4(const float* a, const float* b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
}

__device__ float angle_between_quaternions(const float* q1, const float* q2) {
    float cos_angle = dot4(q1, q2);
    return acosf(fminf(fabsf(cos_angle), 1.0f));
}

extern "C" __global__ void kernel_entry(float* q, const float* t, float* o, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float cos_angle = dot4(q + i*4, t + i*4); // OOB READ: changed i+1 to i
    o[i] = acosf(fminf(fabsf(cos_angle), 1.0f));
}
