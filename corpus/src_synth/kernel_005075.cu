// task: Search `float` array for duplicate elements, storing only first occurrence index
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, int n, float* output) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x * blockDim.x;
    const long long gid = (long long)bid + tid;

    if (gid >= n) return;

    for (int j = 0; j < n; ++j) {
        if (gid == j) {
            output[j] = -1.0f;
        }
        __syncthreads();

        if (input[gid] == input[j]) {
            if (output[j] == -1.0f) {
                output[j] = static_cast<float>(j);
            }
        }
    }
}
