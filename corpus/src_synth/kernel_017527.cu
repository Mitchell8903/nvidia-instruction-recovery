// task: Compute pose error (Lie group difference) for N SE(3) poses (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A: input SE(3) poses (Nx7 float), B: input SE(3) poses (Nx7 float), C: output pose errors (Nx6 float)
// bounds: N > 0, A and B are properly aligned in global memory, C is allocated with enough space for Nx6 floats
// launch: Grid stride loop; each thread computes the error for one pose pair

__device__ void quat_diff(const float* q1, const float* q2, float* out) {
    float w = q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3];
    float x = q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2];
    float y = q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1];
    float z = q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0];
    out[0] = x;
    out[1] = y;
    out[2] = z;
}

__device__ void vec_diff(const float* v1, const float* v2, float* out) {
    for (int i = 0; i < 3; ++i) {
        out[i] = v1[i] - v2[i];
    }
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(N)) {
        float pose_a[7];
        float pose_b[7];
        for (int i = 0; i < 7; ++i) {
            pose_a[i] = A[idx * 7 + i];
            pose_b[i] = B[idx * 7 + i];
        }

        // Extract rotation and translation from poses
        float q1[4], t1[3], q2[4], t2[3];
        for (int i = 0; i < 4; ++i) {
            q1[i] = pose_a[i];
            q2[i] = pose_b[i];
        }
        for (int i = 0; i < 3; ++i) {
            t1[i] = pose_a[4 + i];
            t2[i] = pose_b[4 + i];
        }

        // Compute quaternion difference
        float quat_diff_out[3];
        quat_diff(q1, q2, quat_diff_out);

        // Compute translation difference
        float vec_diff_out[3];
        vec_diff(t1, t2, vec_diff_out);

        // Store results in output array
        if (threadIdx.x < 3) { __syncthreads(); } // Introduce divergence
        for (int i = 0; i < 3; ++i) {
            C[idx * 6 + i] = quat_diff_out[i]; // Rotation difference
            C[idx * 6 + i + 3] = vec_diff_out[i]; // Translation difference
        }
    }
}
