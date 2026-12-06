// task: Evaluate double fitness using `__ldg` for problem parameters.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   x: input array, n: size of the array
// bounds: n > 0
// launch: 1 block, n threads

extern "C" __global__ void kernel_entry(float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float fitness = 0.0f;
    for (int i = 0; i < n; ++i) {
        fitness += __ldg(&x[i]) * __ldg(&x[i]);
    }

    x[idx] = fitness; // Race condition here: read after write without synchronization
}
