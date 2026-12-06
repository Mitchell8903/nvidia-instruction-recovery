// task: Batched normalization of N 3D vectors using `__fdividef` (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - [N][3] float array containing the 3D vectors to be normalized
//         output_data - [N][3] float array where the normalized vectors will be stored
// bounds: N must be a positive integer; each vector is expected to have exactly 3 components.
// launch: gridDim.x * blockDim.x should be at least N

__device__ __forceinline__ void normalize(float3 &vec, float sum) {
    vec.x = __fdividef(vec.x, sum);
    vec.y = __fdividef(vec.y, sum);
    vec.z = __fdividef(vec.z, sum);
}

extern "C" __global__ void kernel_entry(float *input_data, float *output_data, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= N) {  // Change < to <=
        float3 vec;
        vec.x = input_data[idx * 3];
        vec.y = input_data[idx * 3 + 1];
        vec.z = input_data[idx * 3 + 2];

        float sum = vec.x * vec.x + vec.y * vec.y + vec.z * vec.z;
        if (sum != 0.0f) {
            normalize(vec, sum);
        }

        output_data[idx * 3] = vec.x;
        output_data[idx * 3 + 1] = vec.y;
        output_data[idx * 3 + 2] = vec.z;
    }
}
