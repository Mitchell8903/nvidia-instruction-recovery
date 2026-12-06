// task: Power system restoration sequence optimization (binary variables, int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   state: current power system state as binary int
// bounds: state <= 2^31 - 1
// launch: grid-stride loop with block size of at least 1

__device__ __forceinline__ bool is_restored(int state, int line) {
    return (state & (1 << line)) != 0;
}

extern "C" __global__ void kernel_entry(int* state_ptr, int num_lines) {
    const long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id >= num_lines) {
        return;
    }

    int& state = state_ptr[0];
    int line = global_id;

    // Remove or misplace __syncthreads()
    // state |= (1 << line);
    __syncthreads();

    if (!is_restored(state, line)) {
        // Perform restoration sequence for line
        state |= (1 << line);
    }
}
