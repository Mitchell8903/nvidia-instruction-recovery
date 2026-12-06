// task: Compute the length of a 3D vector (float).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   vec: pointer to input vector
// bounds: none
// launch: N threads, each thread processes one vector element
extern "C" __global__ void kernel_entry(float* vec) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3) {
        float length = 0.0f;
        for (int i = 0; i < 3; ++i) {
            length += vec[idx * 3 + i] * vec[idx * 3 + i];
        }
        __syncthreads(); // Remove this barrier to introduce a raw race
        length = sqrt(length);
        vec[idx * 3 + idx] = length;
    }
}
