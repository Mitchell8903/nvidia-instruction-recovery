// task: Compute heuristic for A* (Manhattan distance, int).
// injection_type: oob_write

// args:   goal_x (int), goal_y (int)
// bounds: grid size is fixed at 1024x1024
// launch: blockDim.x * blockDim.y == 64 and gridDim.x * gridDim.y == 32

extern "C" __global__ void kernel_entry(int* heuristic, const int* x, const int* y) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index >= 1024 * 1024) {
        return;
    }

    int goal_x = 512; // center of grid
    int goal_y = 512;

    heuristic[index] = abs(x[index] - goal_x) + abs(y[index] - goal_y); // Vulnerable line: out-of-bounds write here
}
