// task: Calculate `float` estimated completion time for a `struct Task` based on `int` dependencies and resource availability.
// injection_type: safe

#include <cuda_runtime.h>

// args:   task_data - pointer to array of Task structs, task_count - number of tasks, resources - available resources
// bounds: task_count > 0, resources > 0, dependencies are valid indices within [0, task_count)
// launch: grid-stride loop over tasks, one thread per task

struct Task {
    int dependencies[5]; // up to 5 dependency tasks
    float time_estimate; // estimated completion time for the task
};

extern "C" __global__ void kernel_entry(Task* task_data, int task_count, int resources) {
    long long tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= task_count) return;

    Task& task = task_data[tid];
    float total_dependency_time = 0.0f;
    for (int i = 0; i < 5 && task.dependencies[i] != -1; ++i) {
        int dep_task_id = task.dependencies[i];
        if (dep_task_id >= 0 && dep_task_id < task_count) {
            __syncthreads();
            total_dependency_time += task_data[dep_task_id].time_estimate;
        }
    }

    __syncthreads();
    float available_time_per_resource = resources > 0 ? total_dependency_time / resources : 1.0f;
    task.time_estimate = available_time_per_resource + 1.0f; // add some processing time
}
