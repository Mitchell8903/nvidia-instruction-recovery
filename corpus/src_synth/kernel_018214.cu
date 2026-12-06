// task: Rotate keypoints based on detected orientation (float32, apply rotation matrix)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in: input keypoints (x, y), out: output rotated keypoints, mat: rotation matrix (4x4)
// bounds: in/out arrays are at least as large as gridDim.x * blockDim.x, mat is a 4x4 matrix
// launch: dim3 blocks(gridDim.x, gridDim.y), dim3 threads(blockDim.x, blockDim.y)
extern "C" __global__ void kernel_entry(float* in, float* out, const float* mat) {
    int idx = threadIdx.y * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        // Load input
        float x = in[idx * 2];
        float y = in[idx * 2 + 1];

        // Apply rotation matrix
        out[idx * 2]     = x * mat[0] + y * mat[1];
        out[idx * 2 + 1] = x * mat[4] + y * mat[5];

        // Load rotation matrix (race condition)
        float m00 = mat[0], m01 = mat[1], m02 = mat[2], m03 = mat[3];
        float m10 = mat[4], m11 = mat[5], m12 = mat[6], m13 = mat[7];
        float m20 = mat[8], m21 = mat[9], m22 = mat[10], m23 = mat[11];
        float m30 = mat[12], m31 = mat[13], m32 = mat[14], m33 = mat[15];

        // Apply translation if needed (not shown in this simplified example)
    }
}
