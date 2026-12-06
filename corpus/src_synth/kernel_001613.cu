// task: Generate sinusoidal positional encodings for float32
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pos : input position (int)
// bounds: pos >= 0
// launch: grid-stride loop over pos, each thread processes one value
extern "C" __global__ void kernel_entry(int* pos, float* output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= *pos) { // Change from idx < *pos to idx <= *pos
        float angle = static_cast<float>(idx);
        output[idx] = sinf(angle);
    }
}
