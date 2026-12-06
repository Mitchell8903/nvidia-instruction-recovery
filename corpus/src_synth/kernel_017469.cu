// task: Batched quaternion normalization using `rsqrtf` (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   q_ptr: pointer to array of quaternions, n_quats: number of quaternions
// bounds: q_ptr points to valid memory for n_quats * 4 floats
// launch: grid-stride loop over n_quats

extern "C" __global__ void kernel_entry(float* q_ptr, int n_quats) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n_quats) return;

    float q0 = q_ptr[index * 4 + 0];
    float q1 = q_ptr[index * 4 + 1];
    float q2 = q_ptr[index * 4 + 2];
    float q3 = q_ptr[index * 4 + 3];

    float norm_squared = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;

    if (norm_squared > 0.0f) {
        float norm = rsqrtf(norm_squared);
        __syncthreads();
        q_ptr[index * 4 + 0] *= norm;
        q_ptr[index * 4 + 1] *= norm;
        q_ptr[index * 4 + 2] *= norm;
        q_ptr[index * 4 + 3] *= norm;
    }
}
