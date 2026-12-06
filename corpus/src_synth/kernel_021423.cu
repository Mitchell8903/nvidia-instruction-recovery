// task: Evaluate float fitness using Sphere function for cuckoo eggs
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   N - number of eggs, X[] - array of egg positions, F[] - output fitness values
// bounds: N > 0, X[i] is a float in [-100, 100]
// launch: grid stride loop, each thread evaluates one egg

extern "C" __global__ void kernel_entry(int N, float* X, float* F) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N) return;

    long long idx = static_cast<long long>(tid);
    float x = X[idx];
    float fitness = x * x; // Sphere function

    // WAW data race vulnerability: multiple threads write to the same memory address without coordination
    F[0] = fitness;
}
