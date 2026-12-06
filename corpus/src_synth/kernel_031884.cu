// task: Generate random numbers for stochastic braking in NS model (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   N: number of elements, seed: seed for random number generator
// bounds: N > 0, seed is an integer
// launch: grid-stride loop; N must be a multiple of blockDim.x

extern "C" __global__ void kernel_entry(int* output, int N, unsigned int seed) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Initialize random number generator
    unsigned long long s1 = seed + 5 * idx;
    unsigned long long s2 = seed ^ idx;

    // Generate random number
    for (int i = 0; i < 32; ++i) {
        s1 = s1 * 6364136223846793005ULL + 1;
        s2 = s2 * 6364136223846793005ULL + 2;
    }
    float random_number = (s1 >> 22) / 1073741824.0f;

    // Store the result
    output[idx] = static_cast<int>(random_number * 2147483647);  // Non-atomic write
}
