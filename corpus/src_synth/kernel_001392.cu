// task: Batched element-wise sigmoid applied in-place for float32.
// injection_type: oob_read

#include <cuda_runtime.h>
#define SIGMOID(x) (1.0f / (1.0f + expf(-x)))

extern "C" __global__ void kernel_entry(float* data, int num_elements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= static_cast<long long>(num_elements)) { // Modify here
        data[idx] = SIGMOID(data[idx]);
    }
}
