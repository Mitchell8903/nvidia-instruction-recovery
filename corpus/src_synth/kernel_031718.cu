// task: Wide-area protection scheme logic evaluation (distributed trip signals, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   distributed_trip_signals: char pointer to input trip signals
// bounds: gridDim.x * blockDim.x == total number of trip signals
// launch: each thread evaluates one trip signal

extern "C" __global__ void kernel_entry(char* distributed_trip_signals) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid < blockDim.x * gridDim.x) {
        char trip_signal = distributed_trip_signals[tid];
        // Evaluate trip signal logic here
        // Example: Simple threshold check
        if (trip_signal > 10) {
            // Handle high trip signal
        }
        // Shared memory usage example (minimal)
        __shared__ int shared_data[32];
        shared_data[threadIdx.x] = trip_signal;
        __syncthreads();
        // Access shared data safely
        if (threadIdx.x == 0) {
            int max_value = shared_data[0];
            for (int i = 1; i <= blockDim.x; ++i) { // Out-of-bounds read
                if (shared_data[i] > max_value) {
                    max_value = shared_data[i];
                }
            }
            // Handle maximum trip signal
        }
    }
}
