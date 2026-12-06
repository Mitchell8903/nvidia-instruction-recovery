// task: 1D inverse Db4 DWT with dynamic shared memory for filters (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - input array of float values
// bounds: input_data is at least (blockDim.x * gridDim.x) elements long
// launch: 1D block-stride loop, no conditions inside __syncthreads(), bounds checked

extern "C" __global__ void kernel_entry(float* input_data) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    extern __shared__ float shared_filter[];
    shared_filter[0] = -0.5f;
    shared_filter[1] = 0.5f;
    shared_filter[2] = 0.7071f;
    shared_filter[3] = 0.7071f;

    __syncthreads();

    if (idx > 0 && idx < blockDim.x * gridDim.x - 1) {
        float result = 0.0f;
        for (int i = 0; i < 4; ++i) {
            result += shared_filter[i] * input_data[idx + i - 2]; // Out-of-bounds read here
        }
        input_data[idx] = result;
    }
}
