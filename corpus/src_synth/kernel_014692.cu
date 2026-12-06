// task: Generate uniform int numbers (LCG) for permutation indices.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int *output, unsigned long long seed, int N)
{
    // args:   output - pointer to the array where results will be stored
    //        seed   - initial seed value for the LCG
    // bounds: N > 0
    // launch: grid-stride loop

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    unsigned long long a = 1664525; // multiplier
    unsigned long long c = 1013904223; // increment
    unsigned long long m = 4294967296ULL; // modulus

    // Compute the next seed and generate a uniform int number
    unsigned long long next_seed = (a * seed + c) % m;
    int result = static_cast<int>((next_seed / (m / static_cast<unsigned long long>(INT_MAX))) & INT_MAX);

    // Store the result in the output array without atomicity or serialization
    output[tid] = result;  // Vulnerability: WAW data race

    __syncthreads();
}
