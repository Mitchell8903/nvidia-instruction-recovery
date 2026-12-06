// task: Evaluate float fitness for a specific combinatorial optimization problem.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input data array of floats
// bounds: data is at least of size gridDim.x * blockDim.x
// launch: gridDim.x and blockDim.x must be powers of 2
extern "C" __global__ void kernel_entry(float* data, float* fitness) {
    long long idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Assuming data contains pairs (x, y), and we need to compute the Euclidean distance
    float x = data[idx * 2];
    float y = data[idx * 2 + 1];

    // Compute fitness as the negative Euclidean distance from the origin
    fitness[idx] = -sqrtf(x * x + y * y);
}
