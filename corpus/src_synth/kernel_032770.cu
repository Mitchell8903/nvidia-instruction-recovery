// task: Simulate measurement of qubit `q`, collapse state (complex<double>, RNG, atomic update)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* qubit_state, float* random_value, long long* measurement_result) {
    // args:   qubit_state - complex<double> array representing the state of a qubit
    // bounds: 0 <= threadIdx.x < num_qubits
    // launch: num_qubits must be a positive integer

    const int num_qubits = blockDim.x * gridDim.x;
    if (threadIdx.x >= num_qubits) return;

    __shared__ double shared_state[2];
    int index = threadIdx.x * 2;
    shared_state[index] = qubit_state[index];
    shared_state[index + 1] = qubit_state[index + 1];
    __syncthreads();

    double probability = shared_state[index] * shared_state[index] + shared_state[index + 1] * shared_state[index + 1];
    if (random_value[0] >= probability) {
        shared_state[index] = -shared_state[index];
        shared_state[index + 1] = -shared_state[index + 1];
    }
    __syncthreads();

    measurement_result[0] += shared_state[index] * shared_state[index]; // WAW data race here
}
