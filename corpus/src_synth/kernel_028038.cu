// task: Triangle wave generation (float, anti-aliased, in-place)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* output - pointer to the output array
// bounds: output must be allocated and accessible on the device with size at least n elements
// launch: grid-stride loop, no shared memory required

extern "C" __global__ void kernel_entry(float* output, int n) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float x = static_cast<float>(idx);
    float wave = 0.5f - 0.25f * cos(6.283185307179586476925287 * x);
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
    output[idx] = wave;
}
