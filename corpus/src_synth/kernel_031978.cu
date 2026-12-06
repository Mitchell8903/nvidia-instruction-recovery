// task: Collect statistics on turning movements at intersections (int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ int calculate_turn(const int direction_in, const int direction_out) {
    int turn = 0;
    if ((direction_in == 1 && direction_out == -1) || 
        (direction_in == -1 && direction_out == 1)) {
        turn = 180;
    } else if (direction_in != direction_out) {
        turn = 90;
    }
    return turn;
}

extern "C" __global__ void kernel_entry(const int* directions, int* results, const long long num_elements) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < num_elements - 1) {
        const int direction_in = directions[index];
        const int direction_out = directions[index + 1];
        const int turn = calculate_turn(direction_in, direction_out);
        results[index] = turn; // Race condition here
    }
}
