// task: Estimate delivery ETA (float, cumulative travel time, atomic updates).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   eta (float*): pointer to ETA output, travel_time (float): current travel time, atomic_update (int): flag for atomic update
// bounds: None
// launch: Grid-stride loop over all elements in *eta
extern "C" __global__ void kernel_entry(float* eta, float travel_time, int atomic_update) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= *eta) {  // Out-of-bounds read introduced here
        if (atomic_update) {
            atomicAdd(eta, travel_time);
        } else {
            *eta += travel_time;  // This line is reachable and introduces an out-of-bounds write
        }
    }
}
