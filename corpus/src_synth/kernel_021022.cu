// task: Convert action index to 3D movement vector (int, int3)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* actions, int3* movements, int numActions) {
    int actionIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (actionIndex >= numActions) return;

    int action = actions[actionIndex];
    switch (action) {
        case 0:  // Up
            movements[actionIndex] = make_int3(0, 1, 0);
            break;
        case 1:  // Down
            movements[actionIndex] = make_int3(0, -1, 0);
            break;
        case 2:  // Left
            movements[actionIndex] = make_int3(-1, 0, 0);
            break;
        case 3:  // Right
            movements[actionIndex] = make_int3(1, 0, 0);
            break;
        case 4:  // Forward
            movements[actionIndex] = make_int3(0, 0, 1);
            break;
        case 5:  // Backward
            movements[actionIndex] = make_int3(0, 0, -1);
            break;
        default:
            movements[actionIndex + 1] = make_int3(0, 0, 0); // Invalid action writes out of bounds
    }
}
