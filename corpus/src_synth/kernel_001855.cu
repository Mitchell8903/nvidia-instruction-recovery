// task: In-place element-wise add scalar for float32
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data: pointer to the input data (float32), scalar: float32 to add, N: size of the array
// bounds: N > 0, input_data is a valid pointer to at least N elements
// launch: grid-stride loop with block size <= N

extern "C" __global__ void kernel_entry(float* input_data, float scalar, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }

    // Inject out-of-bounds read
    float value = input_data[idx + 1]; // Shifted index by +1

    input_data[idx] += scalar;
}
