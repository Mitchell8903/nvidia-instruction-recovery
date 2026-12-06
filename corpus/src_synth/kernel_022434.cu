// task: Populate an array with node indices for initial permutation (int).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   arr_out - output array of integers to store node indices
// bounds: arr_out has size n
// launch: 1D grid, 1D block, with n threads

extern "C" __global__ void kernel_entry(int* arr_out, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n)) return;

    // Removed the synchronization barrier
    arr_out[idx] = static_cast<int>(idx);
}
