// task: Convert half population to float population.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   halfPopulation (input), floatPopulation (output)
// bounds: both arrays must be of the same size and at least 1 element
// launch: 1 block with gridDim.x threads

extern "C" __global__ void kernel_entry(float* halfPopulation, float* floatPopulation, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        floatPopulation[idx] = static_cast<float>(halfPopulation[idx]); // Injected WAW race
    }
}
