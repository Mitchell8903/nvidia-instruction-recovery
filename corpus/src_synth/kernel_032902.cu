// task: Compute the average gate error for a single gate (float, diamond norm calculation)
// injection_type: safe

#include <cuda_runtime.h>

// args:   gate_data: Pointer to the input gate data (float)
// bounds: gridDim.x * blockDim.x >= number of elements in gate_data
// launch: min(1024, size) per block

extern "C" __global__ void kernel_entry(float* gate_data, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int i = 0; i < 16; ++i) { // Assuming a 4x4 gate
            sum += abs(gate_data[idx * 16 + i]);
        }
        atomicAdd(result, sum / 16.0f);
    }
}
