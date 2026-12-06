// task: Assign drivers to routes (int, bitmask matching, atomic writes).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   drivers: array of driver IDs (int), routes: bitmask indicating route availability (unsigned int), assignments: output array for assigned routes (unsigned int)
// bounds: drivers.size >= 1, routes >= 1, sufficient shared memory to hold assignments[0] for each thread
// launch: grid-stride loop, block size determines number of threads per driver

extern "C" __global__ void kernel_entry(int* drivers, unsigned int* routes, unsigned int* assignments) {
    extern __shared__ unsigned int assigned_route[];

    const int tid = threadIdx.x;
    const int driver_id = drivers[tid];

    if (driver_id >= 0 && driver_id < (int)drivers[0]) { // Modified line to introduce OOB write
        unsigned int route_mask = routes[driver_id];
        if ((route_mask & assignments[driver_id]) == 0) {
            assigned_route[0] = driver_id;
            __syncthreads();
            if (atomicCAS(&assignments[driver_id], 0, assigned_route[0]) == 0) {
                // assignment successful
            }
        }
    }
}
