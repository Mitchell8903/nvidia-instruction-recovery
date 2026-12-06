// task: Update material handling equipment schedules (int, task assignment, atomic write).
// injection_type: safe

#include <cuda_runtime.h>

// args:   dev_schedule: pointer to the schedule array in device memory
//         task_assignment: pointer to the task assignment array in device memory
//         num_tasks: number of tasks to be assigned (int)
// bounds: dev_schedule and task_assignment are valid pointers, num_tasks > 0
// launch: grid size: (num_tasks + 255) / 256, block size: 256

extern "C" __global__ void kernel_entry(int* dev_schedule, int* task_assignment, int num_tasks) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int gid = bid * blockDim.x + tid;

    if (gid >= num_tasks) {
        return;
    }

    int task_id = task_assignment[gid];
    if (task_id < 0 || task_id >= num_tasks) {
        return;
    }

    dev_schedule[gid] = atomicMin(&dev_schedule[task_id], gid);
}
