// task: Evaluate counterparty credit risk exposure (double, sum of potential future exposures)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   exposures: double array of potential future exposures, n_exposures: int number of exposures, max_exposure_index: int maximum index to consider
// bounds: n_exposures <= 1024 * 1024, max_exposure_index < n_exposures
// launch: grid-stride loop with each thread processing a unique exposure

extern "C" __global__ void kernel_entry(double* exposures, int n_exposures, int max_exposure_index) {
    // Shared memory to store intermediate results
    __shared__ double shared_sum[32];

    // Thread index within the block and grid
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = gridDim.x;

    // Initialize shared memory element
    shared_sum[tid] = 0.0;

    // Loop over exposures using grid-stride loop
    for (int i = tid + blockIdx.x * blockDim.x; i < max_exposure_index; i += blockDim.x * gridDim.x) {
        if (i < n_exposures) {
            atomicAdd(&shared_sum[tid], exposures[i]);
        }
    }

    // Reduce the partial sums in shared memory
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
    }
    __syncthreads(); // Moved sync here

    // Write the result to global memory
    if (tid == 0) {
        exposures[bid * blockDim.x] = shared_sum[0];
    }
}
