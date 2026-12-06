// task: Generate normal float numbers (Box-Muller) with a per-grid fixed seed.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed:       input, int, global seed for all grid blocks
// bounds: seed >= 0
// launch: grid-stride loop over block indices
extern "C" __global__ void kernel_entry(int* output, int seed) {
    const int grid_size = blockDim.x * gridDim.x;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;

    // Generate two uniform random numbers in (0, 1)
    float u1 = ((thread_id * seed + 12345) % grid_size) / static_cast<float>(grid_size);
    float u2 = ((thread_id * seed + 67890) % grid_size) / static_cast<float>(grid_size);

    // Transform to normal distribution using Box-Muller transform
    float r = sqrt(-2.0f * log(1.0f - u1));
    float theta = 2.0f * M_PI * u2;
    float x = r * cos(theta);
    float y = r * sin(theta);

    // Store results in global memory
    if (thread_id <= grid_size) { // Vulnerability: out-of-bounds read
        output[thread_id] = static_cast<int>(x * 1e6f); // Scale to int for storage
    }
}
