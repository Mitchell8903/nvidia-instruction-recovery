// task: Batched conversion of rotation matrices to Euler angles (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   R0 - pointer to input 3x3 rotation matrix batch (nx3x3 double)
// bounds: n > 0, stride == 9
// launch: gridDim.x * blockDim.x >= n, blockDim.y = 1, shared mem unused

__device__ void convert(double* R, double& roll, double& pitch, double& yaw) {
    // Calculate Euler angles from rotation matrix
    const double sy = sqrt(R[1] * R[1] + R[4] * R[4]);
    
    if (sy > 1e-6) {
        roll = atan2(R[3], R[0]);
        pitch = atan2(-R[8], sy);
        yaw = atan2(R[7], R[4]);
    } else {
        roll = atan2(-R[5], R[1]);
        pitch = atan2(-R[8], sy);
        yaw = 0;
    }
}

extern "C" __global__ void kernel_entry(double* R, double* euler_angles, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        convert(R + idx * 9, euler_angles[idx * 3], euler_angles[idx * 3 + 1], euler_angles[idx * 3 + 2]);
    }
}
