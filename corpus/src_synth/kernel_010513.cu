// task: Calculate 4x4 matrix inverse for a small number of matrices (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input 4x4 matrix per thread, output 4x4 matrix per thread
// bounds: A must be a valid pointer to 16 floats per thread
// launch: One block per matrix with 16 threads

extern "C" __global__ void kernel_entry(float* A) {
    __shared__ float shared[16];
    
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 16) return;
    
    shared[idx] = A[idx];
    __syncthreads();
    
    float m0 = shared[0], m1 = shared[1], m2 = shared[2], m3 = shared[3];
    float m4 = shared[4], m5 = shared[5], m6 = shared[6], m7 = shared[7];
    float m8 = shared[8], m9 = shared[9], m10 = shared[10], m11 = shared[11];
    float m12 = shared[12], m13 = shared[13], m14 = shared[14], m15 = shared[15];
    
    float det = (m0 * m5 - m1 * m4) * (m10 * m15 - m11 * m14) -
                (m2 * m5 - m3 * m4) * (m8 * m15 - m9 * m14) +
                (m6 * m7 - m7 * m6) * (m8 * m13 - m9 * m12);
    
    if (det == 0.0f) {
        A[idx] = 0.0f;
        return;
    }
    
    float inv_det = 1.0f / det;
    
    shared[0] = (m5 * m15 - m6 * m14) * inv_det;
    shared[1] = -(m1 * m15 - m2 * m14) * inv_det;
    shared[2] = (m1 * m7 - m2 * m6) * inv_det;
    shared[3] = -(m0 * m7 - m1 * m6) * inv_det;
    
    shared[4] = -(m5 * m13 - m6 * m12) * inv_det;
    shared[5] = (m0 * m13 - m1 * m12) * inv_det;
    shared[6] = -(m0 * m5 - m1 * m4) * inv_det;
    shared[7] = (m0 * m6 - m1 * m5) * inv_det;
    
    shared[8] = (m9 * m15 - m10 * m14) * inv_det;
    shared[9] = -(m5 * m15 - m6 * m14) * inv_det;
    shared[10] = (m5 * m11 - m6 * m10) * inv_det;
    shared[11] = -(m0 * m11 - m1 * m10) * inv_det;
    
    shared[12] = -(m9 * m13 - m10 * m12) * inv_det;
    shared[13] = (m4 * m13 - m5 * m12) * inv_det;
    shared[14] = -(m4 * m11 - m5 * m10) * inv_det;
    shared[15] = (m0 * m11 - m1 * m10) * inv_det;
    
    __syncthreads();
    
    idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= 16) return;
    
    A[idx] = shared[idx];
}
