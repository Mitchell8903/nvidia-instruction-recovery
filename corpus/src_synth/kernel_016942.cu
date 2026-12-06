// task: Simulate 1D ECA Rule 137 next state for `int8` cells with periodic boundaries, using `bool` states.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input cell states, out: output cell states, width: number of cells
// bounds: width > 0
// launch: grid stride loop, periodic boundaries
extern "C" __global__ void kernel_entry(int8_t* data, bool* out, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const long long i = static_cast<long long>(idx);

    // Calculate neighbors with periodic boundaries
    const int prev = (i - 1 + width) % width;
    const int next = (i + 1) % width;

    // Apply Rule 137: B2/S345678
    bool cell = data[idx] > 0;
    out[idx] = (cell && (data[prev] + data[next] == 2)) || (!cell && (data[prev] + data[next] == 3));
    data[idx] = static_cast<int8_t>(out[idx]); // Removed __syncthreads() here
}
