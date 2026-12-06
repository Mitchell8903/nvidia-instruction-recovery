// task: Update vehicle states for a network with bi-directional lanes (int)
// injection_type: raw_data_race

// args:   states: pointer to vehicle states, lanes: number of lanes, vehicles: number of vehicles per lane, dt: time step
// bounds: states is a 2D array with dimensions (lanes * vehicles) x 3
// launch: grid size (lanes, 1), block size (vehicles, 1)
extern "C" __global__ void kernel_entry(int* states, int lanes, int vehicles, float dt) {
    int lane = blockIdx.x;
    int vehicle = threadIdx.x;

    if (lane >= lanes || vehicle >= vehicles) return;

    // Shared memory for current and next state
    extern __shared__ int shared_state[];
    int* current_state = shared_state + 0;
    int* next_state = shared_state + vehicles * 3;

    // Load current state into shared memory
    current_state[vehicle] = states[lane * vehicles + vehicle];
    current_state[vehicles + vehicle] = states[lane * vehicles + vehicle + 1];
    current_state[2 * vehicles + vehicle] = states[lane * vehicles + vehicle + 2];

    // Remove the syncthreads here to introduce a RAW race
    // __syncthreads();

    // Compute next state
    int next_x = current_state[vehicle] + static_cast<int>(current_state[vehicles + vehicle] * dt);
    int next_y = current_state[2 * vehicles + vehicle] + static_cast<int>(current_state[vehicles + vehicle] * dt);

    // Bounds check for x and y coordinates
    if (next_x < 0 || next_x >= lanes * vehicles) return;
    if (next_y < 0 || next_y >= lanes * vehicles) return;

    // Store next state back to global memory
    next_state[vehicle] = next_x;
    next_state[vehicles + vehicle] = next_y;
    next_state[2 * vehicles + vehicle] = current_state[vehicles + vehicle];

    __syncthreads();

    // Copy next state to global memory
    states[lane * vehicles + vehicle] = next_state[vehicle];
    states[lane * vehicles + vehicle + 1] = next_state[vehicles + vehicle];
    states[lane * vehicles + vehicle + 2] = next_state[2 * vehicles + vehicle];
}
