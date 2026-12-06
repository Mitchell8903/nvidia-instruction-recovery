// task: Perform `short` integer scaling and offset for `float` atmospheric pressure.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* press_in - input atmospheric pressure array (length N)
//        float scale     - scaling factor
//        float offset    - offset value
// bounds: N > 0, press_in is a valid pointer
// launch: grid-stride loop with block size multiple of 32
extern "C" __global__ void kernel_entry(float* press_in, float scale, float offset) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long N = blockDim.x * gridDim.x;

    if (idx >= N) return;

    short val = static_cast<short>(press_in[idx] * scale + offset);
    press_in[idx] = static_cast<float>(val); // Missing __syncthreads()
}
