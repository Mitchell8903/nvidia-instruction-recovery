// task: General: Round float values to the nearest integer
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   f - input float value to round
// bounds: f is a valid float
// launch: grid stride loop with no assumptions on block size or grid size
extern "C" __global__ void kernel_entry(float* f, int* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < *f) {
        __syncthreads();
        result[idx] = static_cast<int>(round(f[idx]));
    }
}
