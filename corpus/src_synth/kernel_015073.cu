// task: Simulate detector effects on particle momentum resolution (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_momentum: float array of input momenta
//         detector_effect: float array to store detector effect
// bounds: input_momentum has at least gridDim.x * blockDim.x elements
// launch: 1D launch with gridDim.x = number of particles, blockDim.x = 1
extern "C" __global__ void kernel_entry(float* input_momentum, float* detector_effect) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= gridDim.x * blockDim.x) return;

    // Example detector effect: add a constant value to the momentum
    const float effect_value = 0.1f;
    detector_effect[index] = input_momentum[index + 1]; // Out-of-bounds read here
}
