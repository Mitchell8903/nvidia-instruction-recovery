// task: Initialize state vector to |0...0> (complex<double>, global memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   size - number of elements in the state vector
// bounds: size > 0
// launch: grid-stride loop, block_size must divide size

extern "C" __global__ void kernel_entry(double* state, int size) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < static_cast<long long>(size)) {
        // Injected WAW data race vulnerability
        state[0] = 0.0;  // Removed the guard, causing multiple threads to write to state[0]
    }
}
