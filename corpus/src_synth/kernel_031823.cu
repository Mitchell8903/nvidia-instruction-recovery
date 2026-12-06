// task: Handle vehicles exiting a diverge junction (float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* vehicles,  // [in/out] Array of vehicle positions
    int* statuses,   // [out] Array to store exit statuses
    int num_vehicles, // [in] Number of vehicles
    float junction_pos // [in] Position of the diverge junction
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx <= num_vehicles) {  // Change this line to introduce out-of-bounds read
        if (vehicles[idx] > junction_pos) {
            statuses[idx] = 1; // Vehicle has exited the junction
        } else {
            statuses[idx] = 0; // Vehicle is still in the junction
        }
    }
}
