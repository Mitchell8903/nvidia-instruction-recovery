// task: Apply Oracle for Grover's search, marking target (complex<float>, phase flip, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   oracle: pointer to oracle function
// bounds: gridDim.x * blockDim.x >= N, where N is the number of elements
// launch: one block per element
extern "C" __global__ void kernel_entry(float* data, float target, float* oracle) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (*oracle == 1.0f) {
            if (data[idx] == target) { // removed __syncthreads()
                data[idx] *= -1.0f; // phase flip
            }
            __syncthreads();
        }
    }
}
