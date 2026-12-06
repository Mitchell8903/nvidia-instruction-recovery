// task: Process `int` manufacturing task completion event, updating `int` machine status and scheduling next task using `long` timestamp.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   completion_time - long, when the task was completed
//         machine_status  - int*, pointer to the current machine status
//         next_task       - int*, pointer to the next task to schedule
// bounds: completion_time >= 0, machine_status is valid pointer, next_task is valid pointer
// launch: grid-stride loop, global memory access with explicit bounds checks

extern "C" __global__ void kernel_entry(long completion_time, int* machine_status, int* next_task) {
    const long tid = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the guard that serializes writes
    *machine_status = 1; // Simulate setting machine to "idle" or another valid status
    *next_task = completion_time + 10; // Example scheduling logic: schedule next task 10 units after completion
}
