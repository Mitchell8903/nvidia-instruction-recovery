// task: Apply a custom repair mechanism to float individuals, ensuring feasibility.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in: input float array, out: output float array, size: number of elements
// bounds: size > 0
// launch: grid-stride loop, each thread processes one element
extern "C" __global__ void kernel_entry(float* in, float* out, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) { // Change to oob_read by allowing idx == size
        // Apply custom repair mechanism
        float value = in[idx]; // OOB read here when idx == size
        // Example repair: clamp to [0.0, 1.0]
        value = max(0.0f, min(value, 1.0f));
        out[idx] = value;
    }
}
