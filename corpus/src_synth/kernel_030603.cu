// task: CEM compute effective permeability of composite material (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data: pointer to input data, size: number of elements
// bounds: size > 0
// launch: grid-stride loop with blockDim.x = 256

extern "C" __global__ void kernel_entry(float* data, int size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int index = bid * blockDim.x + tid;

    if (index >= size) return;

    // Example computation: compute the average of neighboring elements
    float avg = 0.0f;
    for (int i = -1; i <= 1; ++i) {
        int idx = index + i;
        if (idx < 0 || idx >= size) continue;
        avg += data[idx];
    }
    avg /= 3.0f;

    // Write the result back to global memory
    data[index] = avg; // Vulnerability: out-of-bounds write here
}
