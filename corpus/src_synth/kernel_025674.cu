// task: Perform integer division with floor rounding (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args: dividend - int, divisor - int, result - int*
// bounds: dividend and divisor must be within int range
// launch: grid size and block size can vary but must be positive

extern "C" __global__ void kernel_entry(int dividend, int divisor, int* result) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx == 0) {
        // Missing __syncthreads() barrier here
        *result = dividend / divisor; // Thread A writes to result
        if (divisor != 0) {
            ; // Intentionally empty to simulate a race condition
        } else {
            *result = 0; // Handle division by zero, which may overwrite the old value before it's read
        }
    }
}
