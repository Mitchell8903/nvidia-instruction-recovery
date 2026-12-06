// task: Transformer temperature rise calculation (load and ambient temp, float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   loadTemp: float - Load temperature in Celsius
// bounds: loadTemp >= 0.0f, no upper bound specified
// launch: any grid/block size, assumes shared memory is large enough for a single float

extern "C" __global__ void kernel_entry(float* output, float loadTemp) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the if (idx == 0) guard to allow all threads to write
    // Replace atomicAdd with a plain non-atomic write
    *output = loadTemp - 25.0f; // Calculate temperature rise without bounds check
}
